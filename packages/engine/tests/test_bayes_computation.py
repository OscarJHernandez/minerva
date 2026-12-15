"""Bayesian computation on explicit numbers: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

import itertools
import math
import re

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import bayes_computation as bc


def run(**kwargs: object) -> bc.BayesianComputationResult:
    return bc.bayesian_computation(bc.BayesianComputationInput(**kwargs))  # type: ignore[arg-type]


def rows(result: bc.BayesianComputationResult) -> dict[str, str]:
    return {r.label: r.latex for r in result.rows}


def numbers(latex: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+\.\d+(?:e-?\d+)?|-?\d+", latex)]


# --- EM ---------------------------------------------------------------------------------------------


def test_em_one_step_by_hand() -> None:
    # Data 0 and 2, equal weights, means 0 and 2, unit variances. With a = 1 / (1 + e^-2) and b = 1 - a the
    # responsibilities are (a, b) for the point 0 and (b, a) for the point 2, so both components get weight 1.
    result = run(
        action="em_gmm1d",
        data=["0", "2"],
        weights=["1/2", "1/2"],
        means=["0", "2"],
        variances=["1", "1"],
        steps=1,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    a = 1 / (1 + math.exp(-2))
    b = 1 - a
    resp = numbers(found["Step 1: responsibilities r_ik (rows: points, columns: components)"])
    assert resp == pytest.approx([a, b, b, a], rel=1e-12)
    assert numbers(found["Step 1: weights"]) == pytest.approx([0.5, 0.5], rel=1e-12)
    mu_0, mu_1 = 2 * b, 2 * a
    assert numbers(found["Step 1: means"]) == pytest.approx([mu_0, mu_1], rel=1e-12)
    var_0 = a * mu_0**2 + b * (2 - mu_0) ** 2
    var_1 = b * mu_1**2 + a * (2 - mu_1) ** 2
    assert numbers(found["Step 1: variances"]) == pytest.approx([var_0, var_1], rel=1e-12)
    # log-likelihood at the start: each of the two points has density (1 + e^-2) / (2 sqrt(2 pi))
    start = 2 * math.log(0.5 * (1 + math.exp(-2)) / math.sqrt(2 * math.pi))
    assert numbers(found["Start: log-likelihood"])[0] == pytest.approx(start, rel=1e-12)


def test_em_log_likelihood_never_decreases_over_twenty_steps() -> None:
    result = run(
        action="em_gmm1d",
        data=["1", "2", "3", "8", "9", "10", "4", "7"],
        weights=["1/3", "1/3", "1/3"],
        means=["1", "5", "9"],
        variances=["1", "2", "1"],
        steps=20,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    values = [numbers(r.latex)[0] for r in result.rows if r.label.endswith("log-likelihood")]
    assert len(values) == 21 and all(b >= a - 1e-12 for a, b in itertools.pairwise(values))


def test_em_refusals() -> None:
    base = dict(
        action="em_gmm1d",
        data=["0", "2"],
        weights=["1/2", "1/2"],
        means=["0", "2"],
        variances=["1", "1"],
    )
    assert run(**base).reason == "convention_missing"  # no number of steps
    assert run(**{**base, "steps": 2, "weights": ["1/2", "1/3"]}).reason == "invalid_distribution"
    assert run(**{**base, "steps": 2, "variances": ["1", "0"]}).reason == "invalid_distribution"
    assert run(**{**base, "steps": 2, "means": ["0"]}).reason == "shape_mismatch"
    collapsed = run(**{**base, "steps": 3, "data": ["1", "1"], "means": ["1", "1"]})
    assert collapsed.reason == "degenerate_component"


def test_wrong_m_step_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._m_step

    def wrong(xs, r):  # type: ignore[no-untyped-def]
        out = real(xs, r)
        assert out is not None
        w, mu, var = out
        return w, [mu[0] + mp.mpf("1e-6"), *mu[1:]], var

    monkeypatch.setattr(bc, "_m_step", wrong)
    result = run(
        action="em_gmm1d",
        data=["0", "2", "5"],
        weights=["1/2", "1/2"],
        means=["0", "3"],
        variances=["1", "1"],
        steps=2,
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- ELBO ---------------------------------------------------------------------------------------------


def test_elbo_identity_by_hand() -> None:
    # joint = (1/8, 3/8), p(x) = 1/2, posterior = (1/4, 3/4); q = (1/2, 1/2)
    # ELBO = (1/2) ln(3/16), log p(x) = ln(1/2), KL = (1/2) ln(4/3)
    result = run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1/2", "1/2"])
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["Evidence p(x) = sum_z p(z) p(x | z)"] == "\\frac{1}{2}"
    digits = numbers(found["log p(x), ELBO, KL (30 digits)"])
    assert digits[0] == pytest.approx(math.log(1 / 2), rel=1e-12)
    assert digits[1] == pytest.approx(0.5 * math.log(3 / 16), rel=1e-12)
    assert digits[2] == pytest.approx(0.5 * math.log(4 / 3), rel=1e-12)
    assert digits[0] == pytest.approx(digits[1] + digits[2], rel=1e-12)


def test_elbo_of_the_posterior_equals_the_log_evidence() -> None:
    result = run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1/4", "3/4"])
    assert result.status is Status.OK
    assert rows(result)["KL(q || posterior), exact"] == "0"
    digits = numbers(rows(result)["log p(x), ELBO, KL (30 digits)"])
    assert digits[2] == 0 and digits[0] == pytest.approx(digits[1], rel=1e-12)


def test_elbo_allows_q_to_leave_out_a_value_with_positive_posterior() -> None:
    result = run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1", "0"])
    assert result.status is Status.OK  # KL = ln(1 / (1/4)) = ln 4
    assert numbers(rows(result)["log p(x), ELBO, KL (30 digits)"])[2] == pytest.approx(
        math.log(4), rel=1e-12
    )


def test_elbo_refusals() -> None:
    assert (
        run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"]).reason
        == "convention_missing"
    )
    assert (
        run(action="elbo", prior=["1/2", "1/3"], likelihood=["1/4", "3/4"], q=["1/2", "1/2"]).reason
        == "invalid_distribution"
    )
    assert (
        run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1/2", "1/3"]).reason
        == "invalid_distribution"
    )
    assert (
        run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1/2"]).reason
        == "shape_mismatch"
    )
    assert (
        run(action="elbo", prior=["1/2", "1/2"], likelihood=["0", "0"], q=["1/2", "1/2"]).reason
        == "zero_evidence"
    )
    assert (
        run(action="elbo", prior=["1/2", "1/2"], likelihood=["1", "0"], q=["1/2", "1/2"]).reason
        == "support_mismatch"
    )


def test_wrong_elbo_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._expr

    def wrong(vec):  # type: ignore[no-untyped-def]
        return real(vec) + sp.Rational(1, 10**6)

    monkeypatch.setattr(bc, "_expr", wrong)
    result = run(action="elbo", prior=["1/2", "1/2"], likelihood=["1/4", "3/4"], q=["1/2", "1/2"])
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- CAVI ---------------------------------------------------------------------------------------------

CAVI = dict(
    action="cavi_gaussian", data=["1", "3"], mu0="0", kappa0="1", a0="1", b0="1", initial_e_tau="1"
)


def test_cavi_first_iteration_by_hand() -> None:
    # N = 2, xbar = 2: mu_N = 4/3, lambda_N = 3 E[tau] = 3, a_N = 5/2,
    # C = (1/9 + 25/9) + 16/9 = 14/3, b_N = 1 + (14/3 + 1)/2 = 23/6, E[tau] = (5/2) / (23/6) = 15/23.
    result = run(**CAVI, steps=1)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["Iteration 1: lambda_N = (lambda_0 + N) E[tau]"] == "3"
    assert found["Iteration 1: E[tau] = a_N / b_N"] == "\\frac{15}{23}"
    assert (
        "\\frac{5}{2}"
        in found["Iteration 1: q(tau) = Gamma(a_N, b_N), a_N = a_0 + (N+1)/2 and b_N"]
    )
    assert (
        "\\frac{23}{6}"
        in found["Iteration 1: q(tau) = Gamma(a_N, b_N), a_N = a_0 + (N+1)/2 and b_N"]
    )
    assert next(v for k, v in found.items() if k.startswith("q(mu)")) == "\\frac{4}{3}"
    # exact fixed point: (a_0 + N/2) / (b_0 + C/2) = 2 / (10/3) = 3/5
    assert next(v for k, v in found.items() if k.startswith("Exact fixed point")) == "\\frac{3}{5}"


def test_cavi_converges_monotonically_and_the_elbo_never_decreases() -> None:
    result = run(**CAVI, steps=20)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    elbos = [float(r.latex) for r in result.rows if r.label.endswith("ELBO (15 digits)")]
    assert len(elbos) == 20 and all(b >= a - 1e-9 for a, b in itertools.pairwise(elbos))
    assert [r.latex for r in result.rows if r.label == "Iteration 20: E[tau] = a_N / b_N"]


def test_cavi_refusals() -> None:
    assert run(**{**CAVI, "initial_e_tau": None}, steps=2).reason == "convention_missing"
    assert run(**CAVI).reason == "convention_missing"
    assert run(**{**CAVI, "a0": "0"}, steps=2).reason == "invalid_distribution"


def test_wrong_cavi_elbo_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._elbo_closed

    def wrong(*args):  # type: ignore[no-untyped-def]
        return real(*args) + mp.mpf("1e-6")

    monkeypatch.setattr(bc, "_elbo_closed", wrong)
    assert run(**CAVI, steps=2).status is Status.NOT_VERIFIED


# --- Metropolis-Hastings ---------------------------------------------------------------------------


UNIFORM_PROPOSAL = [["0", "1/2", "1/2"], ["1/2", "0", "1/2"], ["1/2", "1/2", "0"]]


def test_metropolis_kernel_by_hand() -> None:
    # Target (1, 2, 3) / 6. alpha(2 -> 1) = (1/6) / (2/6) = 1/2, alpha(3 -> 1) = 1/3, alpha(3 -> 2) = 2/3.
    result = run(action="metropolis_finite", target=["1", "2", "3"], proposal=UNIFORM_PROPOSAL)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    kernel = sp.Matrix(
        [
            [0, sp.Rational(1, 2), sp.Rational(1, 2)],
            [sp.Rational(1, 4), sp.Rational(1, 4), sp.Rational(1, 2)],
            [sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 2)],
        ]
    )
    assert rows(result)["Transition matrix P"] == sp.latex(kernel)
    assert rows(result)["Stationary distribution (solution of pi P = pi)"] == sp.latex(
        sp.Matrix([[sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 2)]])
    )
    assert any("Irreducible" in c for c in result.conditions)


def test_metropolis_asymmetric_proposal_uses_the_hastings_ratio() -> None:
    # Q(1 -> 2) = 1, Q(2 -> 1) = 1/4, Q(2 -> 3) = 3/4, Q(3 -> 2) = 1; target (1, 1, 1).
    # alpha(1 -> 2) = min(1, (1 * 1/4) / (1 * 1)) = 1/4; alpha(2 -> 1) = min(1, 1 / (1/4)) = 1.
    proposal = [["0", "1", "0"], ["1/4", "0", "3/4"], ["0", "1", "0"]]
    result = run(action="metropolis_finite", target=["1", "1", "1"], proposal=proposal)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert rows(result)["Acceptance probabilities alpha(i, j)"].startswith(
        "\\left[\\begin{matrix}0 & \\frac{1}{4}"
    )
    assert rows(result)["Stationary distribution (solution of pi P = pi)"] == sp.latex(
        sp.Matrix([[sp.Rational(1, 3)] * 3])
    )


def test_metropolis_reducible_chain_is_flagged() -> None:
    identity = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
    result = run(action="metropolis_finite", target=["1", "2", "3"], proposal=identity)
    assert result.status is Status.OK and any("Not irreducible" in c for c in result.conditions)


def test_metropolis_simulation_is_labelled_and_seeded() -> None:
    kwargs = dict(
        action="metropolis_finite",
        target=["1", "2", "3"],
        proposal=UNIFORM_PROPOSAL,
        start=1,
        simulate_steps=3000,
    )
    first = run(**kwargs, seed=7)
    again = run(**kwargs, seed=7)
    assert first.status is Status.OK and rows(first) == rows(again)
    frequencies = numbers(
        next(v for k, v in rows(first).items() if k.startswith("Simulation (seed"))
    )
    assert sum(frequencies) == pytest.approx(1.0, abs=1e-5) and frequencies[2] == max(frequencies)
    assert any("simulated chain" in c for c in first.conditions)
    assert run(**kwargs).reason == "convention_missing"
    assert run(**{**kwargs, "start": None}, seed=7).reason == "convention_missing"
    assert run(**{**kwargs, "start": 9}, seed=7).reason == "shape_mismatch"


def test_metropolis_refusals() -> None:
    assert run(action="metropolis_finite", target=["1", "2"]).reason == "convention_missing"
    assert (
        run(action="metropolis_finite", target=["1", "0"], proposal=[["0", "1"], ["1", "0"]]).reason
        == "invalid_distribution"
    )
    assert (
        run(
            action="metropolis_finite", target=["1", "1"], proposal=[["0", "1/2"], ["1", "0"]]
        ).reason
        == "invalid_distribution"
    )
    assert (
        run(action="metropolis_finite", target=["1", "1"], proposal=UNIFORM_PROPOSAL).reason
        == "shape_mismatch"
    )
    assert (
        run(action="metropolis_finite", target=["1"] * 7, proposal=[["1"] * 7] * 7).reason
        == "too_large"
    )


def test_wrong_kernel_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._mh_kernel

    def wrong(pi, q):  # type: ignore[no-untyped-def]
        alpha, kernel = real(pi, q)
        kernel[0, 1] += sp.Rational(1, 10**6)
        kernel[0, 0] -= sp.Rational(1, 10**6)
        return alpha, kernel

    monkeypatch.setattr(bc, "_mh_kernel", wrong)
    result = run(action="metropolis_finite", target=["1", "2", "3"], proposal=UNIFORM_PROPOSAL)
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- Gibbs ------------------------------------------------------------------------------------------


def test_gibbs_ar1_coefficient_is_rho_squared() -> None:
    # s11 = 1, s12 = 1/2, s22 = 2: rho^2 = (1/4) / 2 = 1/8, v1 = 1 - 1/8 = 7/8, v2 = 2 - 1/4 = 7/4,
    # tau^2 = (1/4)^2 (7/4) + 7/8 = 63/64 = s11 (1 - rho^4) = 1 - 1/64.
    result = run(
        action="gibbs_bivariate_normal", mean=["0", "1"], covariance=[["1", "1/2"], ["1/2", "2"]]
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert (
        found["x-chain: x_{t+1} - m_1 = rho^2 (x_t - m_1) + noise; AR coefficient rho^2"]
        == "\\frac{1}{8}"
    )
    assert found["x-chain: variance of the noise tau^2 = c_1^2 v_2 + v_1"] == "\\frac{63}{64}"
    assert found["Stationary variance tau^2 / (1 - rho^4)"] == "1"
    assert "\\frac{7}{8}" in found["Conditional x | y ~ N(m_1 + (s_12/s_22)(y - m_2), v_1)"]
    assert "\\frac{7}{4}" in found["Conditional y | x ~ N(m_2 + (s_12/s_11)(x - m_1), v_2)"]


def test_gibbs_simulation_follows_the_theory_loosely() -> None:
    kwargs = dict(
        action="gibbs_bivariate_normal",
        mean=["0", "0"],
        covariance=[["1", "4/5"], ["4/5", "1"]],
        start_point=["0", "0"],
        simulate_steps=4000,
    )
    result = run(**kwargs, seed=11)
    assert result.status is Status.OK
    assert (
        rows(result)["x-chain: x_{t+1} - m_1 = rho^2 (x_t - m_1) + noise; AR coefficient rho^2"]
        == "\\frac{16}{25}"
    )
    lag1 = float(next(v for k, v in rows(result).items() if k.startswith("Simulation: lag-1")))
    assert lag1 == pytest.approx(0.64, abs=0.08)
    assert any("simulation" in c for c in result.conditions)
    assert run(**kwargs).reason == "convention_missing"


def test_gibbs_refusals() -> None:
    assert run(action="gibbs_bivariate_normal", mean=["0", "0"]).reason == "convention_missing"
    assert (
        run(
            action="gibbs_bivariate_normal", mean=["0", "0"], covariance=[["1", "1"], ["1", "1"]]
        ).reason
        == "not_positive_definite"
    )
    assert (
        run(
            action="gibbs_bivariate_normal",
            mean=["0", "0"],
            covariance=[["1", "1/2"], ["1/3", "1"]],
        ).reason
        == "invalid_distribution"
    )
    assert (
        run(action="gibbs_bivariate_normal", mean=["0"], covariance=[["1", "0"], ["0", "1"]]).reason
        == "shape_mismatch"
    )


def test_wrong_gibbs_variance_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._gibbs_coefficients

    def wrong(s11, s12, s22):  # type: ignore[no-untyped-def]
        c1, c2, v1, v2 = real(s11, s12, s22)
        return c1, c2, v1 + sp.Rational(1, 10**6), v2

    monkeypatch.setattr(bc, "_gibbs_coefficients", wrong)
    result = run(
        action="gibbs_bivariate_normal", mean=["0", "1"], covariance=[["1", "1/2"], ["1/2", "2"]]
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- HMC --------------------------------------------------------------------------------------------


def test_hmc_one_step_by_hand() -> None:
    # U = q^2 / 2, eps = 1/2, q = 1, p = 0: p_half = -1/4, q' = 7/8, p' = -1/4 - (1/4)(7/8) = -15/32.
    # H_0 = 1/2, H_1 = 49/128 + 225/2048 = 1009/2048, so Delta H = -15/2048 and the move is always accepted.
    result = run(
        action="hmc_step",
        precision=[["1"]],
        position=["1"],
        momentum=["0"],
        step_size="1/2",
        leapfrog_steps=1,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    step1 = found["Step 1: position q, momentum p, H(q, p)"]
    assert "\\frac{7}{8}" in step1 and "\\frac{15}{32}" in step1 and "\\frac{1009}{2048}" in step1
    assert (
        found["Hamiltonian error Delta H = H(q_L, p_L) - H(q_0, p_0), exact"]
        == "- \\frac{15}{2048}"
    )
    assert found["Acceptance probability min(1, exp(-Delta H)), exact"] == "1"
    assert found["Jacobian of the leapfrog map (q_0, p_0) -> (q_L, p_L)"] == sp.latex(
        sp.Matrix(
            [[sp.Rational(7, 8), sp.Rational(1, 2)], [-sp.Rational(15, 32), sp.Rational(7, 8)]]
        )
    )


def test_hmc_unstable_step_size_is_rejected_with_the_exact_probability() -> None:
    # eps = 3 > 2: p_half = -3/2, q' = -7/2, p' = 15/4, H_1 = 421/32, Delta H = 405/32, accept = e^(-405/32).
    result = run(
        action="hmc_step",
        precision=[["1"]],
        position=["1"],
        momentum=["0"],
        step_size="3",
        leapfrog_steps=1,
    )
    assert result.status is Status.OK
    found = rows(result)
    assert (
        found["Hamiltonian error Delta H = H(q_L, p_L) - H(q_0, p_0), exact"] == "\\frac{405}{32}"
    )
    assert float(found["Acceptance probability (30 digits)"]) == pytest.approx(
        math.exp(-405 / 32), rel=1e-12
    )
    assert any("is NOT for these numbers" in c for c in result.conditions)


def test_hmc_two_dimensional_trajectory_is_reversible_and_volume_preserving() -> None:
    result = run(
        action="hmc_step",
        precision=[["2", "1/2"], ["1/2", "1"]],
        position=["1", "0"],
        momentum=["1/2", "1"],
        step_size="1/10",
        leapfrog_steps=30,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert len([r for r in result.rows if r.label.startswith("Step ")]) == 31
    assert (
        sum("Reversibility" in c.name for c in result.checks) == 1
        and sum("Volume" in c.name for c in result.checks) == 1
    )


def test_hmc_refusals() -> None:
    base = dict(
        action="hmc_step",
        precision=[["1"]],
        position=["1"],
        momentum=["0"],
        step_size="1/2",
        leapfrog_steps=2,
    )
    assert run(**{**base, "step_size": None}).reason == "convention_missing"
    assert run(**{**base, "step_size": "0"}).reason == "invalid_distribution"
    assert run(**{**base, "precision": [["-1"]]}).reason == "not_positive_definite"
    assert run(**{**base, "momentum": ["0", "1"]}).reason == "shape_mismatch"
    assert (
        run(
            **{**base, "precision": [["1"]] * 3, "position": ["1"] * 3, "momentum": ["0"] * 3}
        ).reason
        == "too_large"
    )


def test_wrong_leapfrog_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = bc._leapfrog

    def wrong(q, p, prec, eps, steps):  # type: ignore[no-untyped-def]
        path = real(q, p, prec, eps, steps)
        last_q, last_p = path[-1]
        path[-1] = (last_q + sp.Matrix([[sp.Rational(1, 10**6)] * last_q.rows]).T, last_p)
        return path

    monkeypatch.setattr(bc, "_leapfrog", wrong)
    result = run(
        action="hmc_step",
        precision=[["1"]],
        position=["1"],
        momentum=["0"],
        step_size="1/2",
        leapfrog_steps=3,
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows
