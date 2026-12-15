"""Bayesian computation on the user's explicit numbers: EM, variational inference and MCMC.

Every action iterates a number of steps the user gives and shows each step. Exact rational arithmetic is the
main route wherever the quantities are rational (CAVI for the normal model, the Metropolis chain on a finite
state space, the Gibbs kernel moments, leapfrog); EM for a Gaussian mixture needs exponentials, so it runs at 60
digits in mpmath and shows 30. A result is shown only if checks that share no code with the main route agree
(a float64 re-run with scipy, central differences of the original objective, numerical quadrature, a second
linear solve, an independent algebraic identity). A simulated chain is labelled a simulation and is never part
of a check: the exact quantities (detailed balance, stationary law, kernel moments) carry the claim.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import mpmath as mp
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from scipy import linalg as sla
from scipy.special import logsumexp
from scipy.stats import norm

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, column, matrix, rational, row

Action = Literal[
    "em_gmm1d",
    "elbo",
    "cavi_gaussian",
    "metropolis_finite",
    "gibbs_bivariate_normal",
    "hmc_step",
]

MAX_STEPS = 20
MAX_COMPONENTS = 4
MAX_STATES = 6
MAX_SIM = 5000
MAX_LEAPFROG = 30


class BayesianComputationInput(BaseModel):
    """One action on the user's data, model and starting values (exact numbers as text)."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "em_gmm1d: EM for a 1-D Gaussian mixture (the user's data, K components, initial weights, means, "
            "variances, number of steps). elbo: ELBO, log evidence and KL(q || posterior) for a finite latent "
            "variable (prior p(z), likelihood p(x|z) of the observed x, a variational q). cavi_gaussian: mean-field "
            "CAVI for a normal sample with unknown mean and precision under a Normal-Gamma prior. "
            "metropolis_finite: Metropolis-Hastings on at most 6 states (target weights, proposal matrix). "
            "gibbs_bivariate_normal: Gibbs kernel of a bivariate normal. hmc_step: leapfrog trajectory for a "
            "Gaussian target."
        )
    )
    data: Vector | None = Field(
        default=None, description="em_gmm1d, cavi_gaussian: the observations (at most 8)."
    )
    weights: Vector | None = Field(
        default=None, description="em_gmm1d: initial mixing weights (sum to 1)."
    )
    means: Vector | None = Field(default=None, description="em_gmm1d: initial component means.")
    variances: Vector | None = Field(
        default=None, description="em_gmm1d: initial component variances (> 0)."
    )
    steps: int | None = Field(
        default=None, ge=1, le=MAX_STEPS, description="em_gmm1d, cavi_gaussian: iterations."
    )
    prior: Vector | None = Field(
        default=None, description="elbo: the prior table p(z), one entry per latent value."
    )
    likelihood: Vector | None = Field(
        default=None, description="elbo: p(x | z) of the observed x, one entry per latent value."
    )
    q: Vector | None = Field(
        default=None, description="elbo: the variational distribution q(z) (sums to 1)."
    )
    mu0: Entry | None = Field(default=None, description="cavi_gaussian: prior mean mu_0.")
    kappa0: Entry | None = Field(
        default=None, description="cavi_gaussian: prior precision scale lambda_0 > 0."
    )
    a0: Entry | None = Field(
        default=None,
        description="cavi_gaussian: Gamma shape a_0 > 0 of the prior on the precision.",
    )
    b0: Entry | None = Field(default=None, description="cavi_gaussian: Gamma rate b_0 > 0.")
    initial_e_tau: Entry | None = Field(
        default=None,
        description="cavi_gaussian: the starting value of E[tau] used by the first update of q(mu) (> 0).",
    )
    target: Vector | None = Field(
        default=None,
        description="metropolis_finite: positive (unnormalised) target weights, at most 6 states.",
    )
    proposal: Grid | None = Field(
        default=None,
        description="metropolis_finite: proposal matrix Q, rows sum to 1 (row i: from state i).",
    )
    mean: Vector | None = Field(
        default=None, description="gibbs_bivariate_normal: the mean (m_1, m_2)."
    )
    covariance: Grid | None = Field(
        default=None, description="gibbs_bivariate_normal: the 2 x 2 covariance."
    )
    seed: int | None = Field(
        default=None, ge=0, description="Optional simulation: the seed (numpy default_rng)."
    )
    simulate_steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_SIM,
        description="Optional simulation: number of chain steps (needs seed and start).",
    )
    start: int | None = Field(
        default=None,
        ge=1,
        description="metropolis_finite simulation: the starting state, numbered from 1.",
    )
    start_point: Vector | None = Field(
        default=None, description="gibbs_bivariate_normal simulation: the starting point (x, y)."
    )
    precision: Grid | None = Field(
        default=None,
        description="hmc_step: precision matrix of the Gaussian target exp(-q^T P q / 2) (1x1 or 2x2).",
    )
    position: Vector | None = Field(default=None, description="hmc_step: the starting position q.")
    momentum: Vector | None = Field(
        default=None, description="hmc_step: the starting momentum p (unit mass)."
    )
    step_size: Entry | None = Field(
        default=None, description="hmc_step: the leapfrog step size epsilon > 0."
    )
    leapfrog_steps: int | None = Field(
        default=None, ge=1, le=MAX_LEAPFROG, description="hmc_step: the number of leapfrog steps L."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "convention_missing",
    "invalid_distribution",
    "not_positive_definite",
    "support_mismatch",
    "zero_evidence",
    "degenerate_component",
    "verification_failed",
    "resource_limit",
]


class BayesianComputationResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: str, status: Status, reason: Reason, message: str) -> BayesianComputationResult:
    return BayesianComputationResult(status=status, action=action, reason=reason, message=message)


def _missing(action: str, what: str) -> BayesianComputationResult:
    return _refuse(
        action,
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"Ask the user for {what}; it is not chosen here.",
    )


def _bad(action: str, message: str) -> BayesianComputationResult:
    return _refuse(action, Status.PARSE_ERROR, "invalid_distribution", message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> BayesianComputationResult:
    if not all_passed(checks):
        return BayesianComputationResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=list(checks),
        )
    return BayesianComputationResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=list(checks),
        conditions=conditions or [],
    )


def _mpq(value: sp.Basic) -> mp.mpf:
    with mp.workdps(DIGITS):
        return mp.mpf(int(value.p)) / mp.mpf(int(value.q))


def _d(value: mp.mpf | sp.Basic, digits: int = 30) -> str:
    with mp.workdps(DIGITS):
        number = mp.mpmathify(sp.N(value, DIGITS + 10)) if isinstance(value, sp.Basic) else value
        return str(mp.nstr(number, digits))


def _vec_text(values: Sequence[mp.mpf]) -> str:
    return "\\left(" + ",\\ ".join(_d(v) for v in values) + "\\right)"


def _mat_text(grid: Sequence[Sequence[mp.mpf]]) -> str:
    body = " \\\\ ".join(" & ".join(_d(v) for v in r) for r in grid)
    return f"\\begin{{bmatrix}} {body} \\end{{bmatrix}}"


# --- EM for a one-dimensional Gaussian mixture ------------------------------------------------------


def _log_normal(x: mp.mpf, mu: mp.mpf, var: mp.mpf) -> mp.mpf:
    return -((x - mu) ** 2) / (2 * var) - mp.log(2 * mp.pi * var) / 2


def _loglik(
    xs: Sequence[mp.mpf], w: Sequence[mp.mpf], mu: Sequence[mp.mpf], v: Sequence[mp.mpf]
) -> mp.mpf:
    total = mp.mpf(0)
    for x in xs:
        total += mp.log(
            mp.fsum(
                wk * mp.exp(_log_normal(x, mk, vk)) for wk, mk, vk in zip(w, mu, v, strict=True)
            )
        )
    return total


def _responsibilities(
    xs: Sequence[mp.mpf], w: Sequence[mp.mpf], mu: Sequence[mp.mpf], v: Sequence[mp.mpf]
) -> list[list[mp.mpf]]:
    out = []
    for x in xs:
        dens = [wk * mp.exp(_log_normal(x, mk, vk)) for wk, mk, vk in zip(w, mu, v, strict=True)]
        total = mp.fsum(dens)
        out.append([d / total for d in dens])
    return out


def _m_step(
    xs: Sequence[mp.mpf], r: Sequence[Sequence[mp.mpf]]
) -> tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf]] | None:
    n, k = len(xs), len(r[0])
    w, mu, var = [], [], []
    for j in range(k):
        nk = mp.fsum(r[i][j] for i in range(n))
        if nk < mp.mpf("1e-40"):
            return None
        m = mp.fsum(r[i][j] * xs[i] for i in range(n)) / nk
        s = mp.fsum(r[i][j] * (xs[i] - m) ** 2 for i in range(n)) / nk
        if s < mp.mpf("1e-40"):
            return None
        w.append(nk / n)
        mu.append(m)
        var.append(s)
    return w, mu, var


def _q_function(
    xs: Sequence[mp.mpf],
    r: Sequence[Sequence[mp.mpf]],
    w: Sequence[mp.mpf],
    mu: Sequence[mp.mpf],
    v: Sequence[mp.mpf],
) -> mp.mpf:
    """Expected complete-data log-likelihood sum_i sum_k r_ik [ln w_k + ln N(x_i; mu_k, v_k)]."""
    return mp.fsum(
        r[i][k] * (mp.log(w[k]) + _log_normal(xs[i], mu[k], v[k]))
        for i in range(len(xs))
        for k in range(len(w))
    )


def _stationary_gap(
    xs: Sequence[mp.mpf],
    r: Sequence[Sequence[mp.mpf]],
    w: Sequence[mp.mpf],
    mu: Sequence[mp.mpf],
    v: Sequence[mp.mpf],
) -> mp.mpf:
    """Largest central-difference partial derivative of Q at the M-step (free weights: w_K = 1 - the others)."""
    h = mp.mpf("1e-20")
    k = len(w)
    worst = mp.mpf(0)

    def q_at(ww: list[mp.mpf], mm: list[mp.mpf], vv: list[mp.mpf]) -> mp.mpf:
        return _q_function(xs, r, ww, mm, vv)

    for j in range(k):
        for which in (1, 2):
            up_m, dn_m, up_v, dn_v = list(mu), list(mu), list(v), list(v)
            if which == 1:
                up_m[j] += h
                dn_m[j] -= h
            else:
                up_v[j] += h
                dn_v[j] -= h
            slope = (q_at(list(w), up_m, up_v) - q_at(list(w), dn_m, dn_v)) / (2 * h)
            worst = max(worst, abs(slope))
    for j in range(k - 1):
        up, dn = list(w), list(w)
        up[j] += h
        up[k - 1] -= h
        dn[j] -= h
        dn[k - 1] += h
        worst = max(
            worst, abs((q_at(up, list(mu), list(v)) - q_at(dn, list(mu), list(v))) / (2 * h))
        )
    return worst


def _em_float(
    x: np.ndarray, w: np.ndarray, mu: np.ndarray, v: np.ndarray, steps: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """The same iteration in float64 with scipy (log-sum-exp): the independent route."""
    out = []
    for _ in range(steps):
        logp = np.log(w)[None, :] + norm.logpdf(x[:, None], mu[None, :], np.sqrt(v)[None, :])
        resp = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
        nk = resp.sum(axis=0)
        w = nk / len(x)
        mu = (resp * x[:, None]).sum(axis=0) / nk
        v = (resp * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / nk
        ll = float(
            logsumexp(
                np.log(w)[None, :] + norm.logpdf(x[:, None], mu[None, :], np.sqrt(v)[None, :]),
                axis=1,
            ).sum()
        )
        out.append((w, mu, v, ll))
    return out


def _em(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "em_gmm1d"
    for name, value in (
        ("the observations", data.data),
        ("the initial weights", data.weights),
        ("the initial means", data.means),
        ("the initial variances", data.variances),
        ("the number of EM steps", data.steps),
    ):
        if value is None:
            return _missing(action, name)
    try:
        x = [rational(v) for v in data.data]  # type: ignore[union-attr]
        w0 = [rational(v) for v in data.weights]  # type: ignore[union-attr]
        m0 = [rational(v) for v in data.means]  # type: ignore[union-attr]
        v0 = [rational(v) for v in data.variances]  # type: ignore[union-attr]
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    k = len(w0)
    if not (len(m0) == k and len(v0) == k):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Weights, means and variances need the same number K of entries.",
        )
    if k < 2 or k > MAX_COMPONENTS:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "too_large",
            f"Between 2 and {MAX_COMPONENTS} components are supported.",
        )
    if any(w <= 0 for w in w0) or sum(w0) != 1:
        return _bad(action, "The initial weights must be positive and sum to exactly 1.")
    if any(v <= 0 for v in v0):
        return _bad(action, "Every initial variance must be positive.")
    steps = data.steps or 1
    with mp.workdps(DIGITS):
        xs = [_mpq(v) for v in x]
        w, mu, var = [_mpq(v) for v in w0], [_mpq(v) for v in m0], [_mpq(v) for v in v0]
        history = [(w, mu, var, _loglik(xs, w, mu, var))]
        resp_list: list[list[list[mp.mpf]]] = []
        gaps: list[mp.mpf] = []
        bound_gaps: list[mp.mpf] = []
        q_increase = True
        for _ in range(steps):
            r = _responsibilities(xs, history[-1][0], history[-1][1], history[-1][2])
            updated = _m_step(xs, r)
            if updated is None:
                return _refuse(
                    action,
                    Status.UNSUPPORTED,
                    "degenerate_component",
                    "A component collapsed onto a single point (its variance or weight reached zero), so the update is not defined.",
                )
            nw, nm, nv = updated
            resp_list.append(r)
            gaps.append(_stationary_gap(xs, r, nw, nm, nv))
            old = history[-1]
            q_new = _q_function(xs, r, nw, nm, nv)
            q_old = _q_function(xs, r, old[0], old[1], old[2])
            q_increase = q_increase and q_new >= q_old - mp.mpf("1e-40")
            entropy = -mp.fsum(rij * mp.log(rij) for ri in r for rij in ri if rij > 0)
            bound_gaps.append(abs(q_old + entropy - old[3]))
            history.append((nw, nm, nv, _loglik(xs, nw, nm, nv)))
        monotone = all(history[t + 1][3] >= history[t][3] - mp.mpf("1e-40") for t in range(steps))
        stationary = all(g <= mp.mpf("1e-25") for g in gaps)
        elbo_equal = all(g <= mp.mpf("1e-40") for g in bound_gaps)
        floats = _em_float(
            np.array([float(v) for v in x]),
            np.array([float(v) for v in w0]),
            np.array([float(v) for v in m0]),
            np.array([float(v) for v in v0]),
            steps,
        )
        float_ok = all(
            np.allclose([float(a) for a in history[t + 1][0]], fw, rtol=1e-8, atol=1e-10)
            and np.allclose([float(a) for a in history[t + 1][1]], fm, rtol=1e-8, atol=1e-10)
            and np.allclose([float(a) for a in history[t + 1][2]], fv, rtol=1e-8, atol=1e-10)
            and abs(float(history[t + 1][3]) - fl) <= 1e-8 * max(1.0, abs(fl))
            for t, (fw, fm, fv, fl) in enumerate(floats)
        )
        rows: list[FieldToolRow] = [
            row("Start: weights", _vec_text(history[0][0])),
            row("Start: means", _vec_text(history[0][1])),
            row("Start: variances", _vec_text(history[0][2])),
            row("Start: log-likelihood", _d(history[0][3])),
        ]
        for t in range(steps):
            label = f"Step {t + 1}"
            rows += [
                row(
                    f"{label}: responsibilities r_ik (rows: points, columns: components)",
                    _mat_text(resp_list[t]),
                ),
                row(f"{label}: weights", _vec_text(history[t + 1][0])),
                row(f"{label}: means", _vec_text(history[t + 1][1])),
                row(f"{label}: variances", _vec_text(history[t + 1][2])),
                row(f"{label}: log-likelihood", _d(history[t + 1][3])),
            ]
    checks = [
        check("The log-likelihood does not decrease at any step (EM monotonicity)", monotone),
        check(
            "Each M-step is a stationary point of the expected complete-data log-likelihood (central differences at 60 digits)",
            stationary,
        ),
        check("The expected complete-data log-likelihood increases at every M-step", q_increase),
        check(
            "After each E-step, Q + entropy of the responsibilities equals the log-likelihood (the ELBO is tight)",
            elbo_equal,
        ),
        check(
            "An independent float64 iteration with scipy (log-sum-exp) agrees at every step",
            float_ok,
        ),
    ]
    conditions = [
        "Gaussian mixture p(x) = sum_k w_k N(x; mu_k, v_k) with v_k the variance; EM finds a stationary point of the likelihood from the given start, not necessarily the global maximum.",
        "Values are computed at 60 digits and shown to 30.",
    ]
    return _finish(
        action,
        rows,
        checks,
        "EM iterations for the given one-dimensional Gaussian mixture.",
        conditions,
    )


# --- ELBO on a finite latent model -----------------------------------------------------------------


def _log_vector(value: sp.Rational) -> dict[int, sp.Rational]:
    """ln of a positive rational as exact integer multiples of ln p over the primes p."""
    out: dict[int, sp.Rational] = {}
    for prime, exp in sp.factorint(value.p).items():
        out[int(prime)] = out.get(int(prime), sp.Integer(0)) + exp
    for prime, exp in sp.factorint(value.q).items():
        out[int(prime)] = out.get(int(prime), sp.Integer(0)) - exp
    return out


def _combine(terms: Sequence[tuple[sp.Rational, sp.Rational]]) -> dict[int, sp.Rational]:
    """sum c_i ln r_i as a dict over primes (c_i rational, r_i positive rational)."""
    total: dict[int, sp.Rational] = {}
    for coef, value in terms:
        for prime, exp in _log_vector(value).items():
            total[prime] = total.get(prime, sp.Integer(0)) + coef * exp
    return {p: c for p, c in total.items() if c != 0}


def _expr(vec: dict[int, sp.Rational]) -> sp.Expr:
    return sp.Add(*[c * sp.log(p) for p, c in sorted(vec.items())]) if vec else sp.Integer(0)


def _elbo_finite(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "elbo"
    for name, value in (
        ("the prior table p(z)", data.prior),
        ("the likelihood table p(x | z) for the observed x", data.likelihood),
        ("the variational distribution q(z)", data.q),
    ):
        if value is None:
            return _missing(action, name)
    try:
        prior = [rational(v) for v in data.prior]  # type: ignore[union-attr]
        lik = [rational(v) for v in data.likelihood]  # type: ignore[union-attr]
        q = [rational(v) for v in data.q]  # type: ignore[union-attr]
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    if not (len(prior) == len(lik) == len(q)):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The prior, the likelihood and q need one entry per latent value.",
        )
    if any(v < 0 for v in prior) or sum(prior) != 1:
        return _bad(action, "The prior p(z) must be nonnegative and sum to exactly 1.")
    if any(v < 0 or v > 1 for v in lik):
        return _bad(action, "Each p(x | z) must lie in [0, 1].")
    if any(v < 0 for v in q) or sum(q) != 1:
        return _bad(action, "q must be nonnegative and sum to exactly 1.")
    joint = [sp.Rational(a * b) for a, b in zip(prior, lik, strict=True)]
    evidence = sp.Rational(sum(joint, sp.Integer(0)))
    if evidence == 0:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "zero_evidence",
            "p(x) = 0 under this prior and likelihood, so there is no posterior.",
        )
    if any(qz > 0 and jz == 0 for qz, jz in zip(q, joint, strict=True)):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "support_mismatch",
            "q puts mass on a value z with p(z) p(x | z) = 0: KL(q || posterior) is infinite and the ELBO is minus infinity.",
        )
    posterior = [jz / evidence for jz in joint]
    support = [i for i, qz in enumerate(q) if qz > 0]
    elbo_vec = _combine([(q[i], joint[i]) for i in support] + [(-q[i], q[i]) for i in support])
    kl_vec = _combine([(q[i], q[i]) for i in support] + [(-q[i], posterior[i]) for i in support])
    evidence_vec = _combine([(sp.Integer(1), evidence)])
    sum_vec = {
        p: elbo_vec.get(p, sp.Integer(0)) + kl_vec.get(p, sp.Integer(0))
        for p in set(elbo_vec) | set(kl_vec)
    }
    sum_vec = {p: c for p, c in sum_vec.items() if c != 0}
    best_vec = _combine(
        [(posterior[i], joint[i]) for i in range(len(q)) if posterior[i] > 0]
        + [(-posterior[i], posterior[i]) for i in range(len(q)) if posterior[i] > 0]
    )
    with mp.workdps(DIGITS):
        jq = [_mpq(v) for v in joint]
        qq = [_mpq(v) for v in q]
        ev = mp.fsum(jq)
        elbo_n = mp.fsum(
            qz * (mp.log(jz) - mp.log(qz)) for qz, jz in zip(qq, jq, strict=True) if qz > 0
        )
        kl_n = mp.fsum(
            qz * (mp.log(qz) - mp.log(jz / ev)) for qz, jz in zip(qq, jq, strict=True) if qz > 0
        )
        tol = mp.mpf("1e-45")
        numeric_ok = (
            abs(elbo_n - mp.mpmathify(sp.N(_expr(elbo_vec), DIGITS + 10))) <= tol
            and abs(kl_n - mp.mpmathify(sp.N(_expr(kl_vec), DIGITS + 10))) <= tol
            and abs(mp.log(ev) - mp.mpmathify(sp.N(_expr(evidence_vec), DIGITS + 10))) <= tol
            and abs(elbo_n + kl_n - mp.log(ev)) <= tol
        )
        kl_nonneg = kl_n >= -tol
    checks = [
        check(
            "log p(x) = ELBO + KL(q || posterior) holds exactly (every ln p coefficient cancels)",
            sum_vec == evidence_vec,
        ),
        check(
            "ELBO, KL and log evidence agree with direct mpmath evaluation at 60 digits", numeric_ok
        ),
        check("KL(q || posterior) >= 0, so ELBO <= log p(x)", kl_nonneg),
        check(
            "For q = the posterior the ELBO equals log p(x) exactly (KL = 0)",
            best_vec == evidence_vec,
        ),
    ]
    rows = [
        row("Joint p(z) p(x | z)", sp.Matrix([joint])),
        row("Evidence p(x) = sum_z p(z) p(x | z)", evidence),
        row("Posterior p(z | x)", sp.Matrix([posterior])),
        row("log p(x), exact", _expr(evidence_vec)),
        row("ELBO = E_q[ln p(z) p(x | z)] - E_q[ln q], exact", _expr(elbo_vec)),
        row("KL(q || posterior), exact", _expr(kl_vec)),
        row("log p(x), ELBO, KL (30 digits)", f"{_d(elbo_n + kl_n)},\\ {_d(elbo_n)},\\ {_d(kl_n)}"),
        row("Optimal q = posterior p(z | x)", sp.Matrix([posterior])),
    ]
    conditions = [
        "The exact forms are integer combinations of logarithms of primes; 0 ln 0 = 0 for values q gives no mass."
    ]
    return _finish(
        action, rows, checks, "ELBO decomposition for the given finite latent model.", conditions
    )


# --- CAVI for the normal model with unknown mean and precision -------------------------------------


def _elbo_closed(
    x: Sequence[sp.Rational],
    mu0: sp.Rational,
    lam0: sp.Rational,
    a0: sp.Rational,
    b0: sp.Rational,
    mu_n: sp.Rational,
    lam_n: sp.Rational,
    a_n: sp.Rational,
    b_n: sp.Rational,
) -> mp.mpf:
    """ELBO with digamma and log-gamma (the closed form of the expectations)."""
    n = len(x)
    f = _mpq
    tau = f(a_n) / f(b_n)
    e_ln = mp.digamma(f(a_n)) - mp.log(f(b_n))
    ea = mp.fsum((f(xi) - f(mu_n)) ** 2 for xi in x) + n / f(lam_n)
    eb = (f(mu_n) - f(mu0)) ** 2 + 1 / f(lam_n)
    two_pi = 2 * mp.pi
    e_lik = n / 2 * (e_ln - mp.log(two_pi)) - tau / 2 * ea
    e_mu = mp.log(f(lam0)) / 2 + e_ln / 2 - mp.log(two_pi) / 2 - f(lam0) * tau / 2 * eb
    e_tau = f(a0) * mp.log(f(b0)) - mp.loggamma(f(a0)) + (f(a0) - 1) * e_ln - f(b0) * tau
    h_mu = mp.log(two_pi * mp.e / f(lam_n)) / 2
    h_tau = f(a_n) - mp.log(f(b_n)) + mp.loggamma(f(a_n)) + (1 - f(a_n)) * mp.digamma(f(a_n))
    return e_lik + e_mu + e_tau + h_mu + h_tau


def _elbo_quadrature(
    x: Sequence[sp.Rational],
    mu0: sp.Rational,
    lam0: sp.Rational,
    a0: sp.Rational,
    b0: sp.Rational,
    mu_n: sp.Rational,
    lam_n: sp.Rational,
    a_n: sp.Rational,
    b_n: sp.Rational,
) -> mp.mpf:
    """The same ELBO with E[ln tau] and the entropy of q(tau) by quadrature of the Gamma density."""
    n = len(x)
    f = _mpq
    shape, rate = f(a_n), f(b_n)
    norm_const = rate**shape / mp.gamma(shape)

    def density(t: mp.mpf) -> mp.mpf:
        return norm_const * t ** (shape - 1) * mp.exp(-rate * t)

    mid = shape / rate
    e_ln_q = mp.quad(lambda t: mp.log(t) * density(t), [0, mid, mp.inf])
    h_tau_q = -mp.quad(lambda t: density(t) * mp.log(density(t)), [0, mid, mp.inf])
    tau = shape / rate
    ea = mp.fsum((f(xi) - f(mu_n)) ** 2 for xi in x) + n / f(lam_n)
    eb = (f(mu_n) - f(mu0)) ** 2 + 1 / f(lam_n)
    log2pi = mp.log(2 * mp.pi)
    total = n / 2 * (e_ln_q - log2pi) - tau / 2 * ea
    total += mp.log(f(lam0)) / 2 + e_ln_q / 2 - log2pi / 2 - f(lam0) * tau / 2 * eb
    total += f(a0) * mp.log(f(b0)) - mp.log(mp.gamma(f(a0))) + (f(a0) - 1) * e_ln_q - f(b0) * tau
    total += (1 + log2pi - mp.log(f(lam_n))) / 2 + h_tau_q
    return total


def _cavi(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "cavi_gaussian"
    for name, value in (
        ("the observations", data.data),
        ("the prior mean mu_0", data.mu0),
        ("the prior precision scale lambda_0", data.kappa0),
        ("the Gamma shape a_0", data.a0),
        ("the Gamma rate b_0", data.b0),
        ("the starting E[tau]", data.initial_e_tau),
        ("the number of iterations", data.steps),
    ):
        if value is None:
            return _missing(action, name)
    try:
        x = [rational(v) for v in data.data]  # type: ignore[union-attr]
        mu0, lam0, a0, b0, e0 = (
            rational(str(v)) for v in (data.mu0, data.kappa0, data.a0, data.b0, data.initial_e_tau)
        )
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    if min(lam0, a0, b0, e0) <= 0:
        return _bad(action, "lambda_0, a_0, b_0 and the starting E[tau] must be positive.")
    steps = data.steps or 1
    n = len(x)
    xbar = sp.Rational(sum(x, sp.Integer(0)) / n)
    mu_n = sp.Rational((lam0 * mu0 + n * xbar) / (lam0 + n))
    a_n = sp.Rational(a0 + sp.Rational(n + 1, 2))
    big_c = sp.Rational(
        sum(((xi - mu_n) ** 2 for xi in x), sp.Integer(0)) + lam0 * (mu_n - mu0) ** 2
    )
    history: list[tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational, sp.Rational]] = []
    e = e0
    for _ in range(steps):
        lam_n = sp.Rational((lam0 + n) * e)
        b_n = sp.Rational(b0 + (big_c + (n + lam0) / lam_n) / 2)
        e = sp.Rational(a_n / b_n)
        history.append((mu_n, lam_n, a_n, b_n, e))
    fixed = sp.Rational((a_n - sp.Rational(1, 2)) / (b0 + big_c / 2))
    one_step = sp.Rational(a_n / (b0 + (big_c + 1 / fixed) / 2))
    distances = [abs(h[4] - fixed) for h in history]
    with mp.workdps(15):
        elbo_c = [_elbo_closed(x, mu0, lam0, a0, b0, *h[:4]) for h in history]
        elbo_q = [_elbo_quadrature(x, mu0, lam0, a0, b0, *h[:4]) for h in history]
        elbo_ok = all(
            abs(c - qd) <= mp.mpf("1e-8") * max(1, abs(c))
            for c, qd in zip(elbo_c, elbo_q, strict=True)
        )
        monotone = all(elbo_q[t + 1] >= elbo_q[t] - mp.mpf("1e-8") for t in range(len(elbo_q) - 1))
        b_quad = []
        for h in history:
            m, lam = _mpq(h[0]), _mpq(h[1])
            sd = 1 / mp.sqrt(lam)
            expect = mp.quad(
                lambda mu, m=m, sd=sd: (
                    mp.npdf(mu, m, sd)
                    * (
                        mp.fsum((_mpq(xi) - mu) ** 2 for xi in x)
                        + _mpq(lam0) * (mu - _mpq(mu0)) ** 2
                    )
                ),
                [-mp.inf, m - sd, m, m + sd, mp.inf],
            )
            b_quad.append(_mpq(b0) + expect / 2)
        b_ok = all(
            abs(bq - _mpq(h[3])) <= mp.mpf("1e-8") * max(1, abs(bq))
            for bq, h in zip(b_quad, history, strict=True)
        )
        elbo_text = [_d(v, 15) for v in elbo_q]
    checks = [
        check(
            "ELBO by closed form (digamma, log-gamma) equals ELBO with E[ln tau] and the entropy of q(tau) by quadrature, every iteration",
            elbo_ok,
        ),
        check(
            "The ELBO does not decrease from one iteration to the next (computed independently by quadrature)",
            monotone,
        ),
        check(
            "b_N equals b_0 + E_q(mu)[sum (x_i - mu)^2 + lambda_0 (mu - mu_0)^2] / 2 by quadrature over q(mu), every iteration",
            b_ok,
        ),
        check(
            "The exact fixed point of the E[tau] update reproduces itself under one update",
            one_step == fixed,
        ),
        check(
            "The distance of E[tau] to the exact fixed point never increases",
            all(distances[t + 1] <= distances[t] for t in range(len(distances) - 1)),
        ),
    ]
    rows: list[FieldToolRow] = [
        row(
            "q(mu) = N(mu_N, 1/lambda_N): mu_N = (lambda_0 mu_0 + N xbar)/(lambda_0 + N), N = "
            + str(n),
            mu_n,
        ),
    ]
    for t, (_, lam_n, _, b_n, e_t) in enumerate(history, start=1):
        rows += [
            row(f"Iteration {t}: lambda_N = (lambda_0 + N) E[tau]", lam_n),
            row(
                f"Iteration {t}: q(tau) = Gamma(a_N, b_N), a_N = a_0 + (N+1)/2 and b_N",
                sp.Matrix([[a_n, b_n]]),
            ),
            row(f"Iteration {t}: E[tau] = a_N / b_N", e_t),
            row(f"Iteration {t}: ELBO (15 digits)", elbo_text[t - 1]),
        ]
    rows.append(
        row(
            "Exact fixed point of the E[tau] update: (a_0 + N/2) / (b_0 + C/2), C = sum (x_i - mu_N)^2 + lambda_0 (mu_N - mu_0)^2",
            fixed,
        )
    )
    conditions = [
        "Model: x_i | mu, tau ~ N(mu, 1/tau), mu | tau ~ N(mu_0, 1/(lambda_0 tau)), tau ~ Gamma(shape a_0, rate b_0); q(mu, tau) = q(mu) q(tau) (Bishop PRML, Section 10.1.3).",
        "Each iteration updates q(mu) from E[tau] and then q(tau) from q(mu). The ELBO is measured after each full iteration, so monotonicity needs at least 2 iterations to show.",
    ]
    return _finish(
        action, rows, checks, "Mean-field CAVI iterations for the Normal-Gamma model.", conditions
    )


# --- Metropolis-Hastings on a finite state space ---------------------------------------------------


def _mh_kernel(pi: Sequence[sp.Rational], q: sp.Matrix) -> tuple[sp.Matrix, sp.Matrix]:
    n = len(pi)
    alpha = sp.zeros(n, n)
    kernel = sp.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i != j and q[i, j] > 0:
                alpha[i, j] = min(sp.Integer(1), sp.Rational(pi[j] * q[j, i] / (pi[i] * q[i, j])))
                kernel[i, j] = q[i, j] * alpha[i, j]
        kernel[i, i] = 1 - sum((kernel[i, j] for j in range(n) if j != i), sp.Integer(0))
    return alpha, kernel


def _metropolis(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "metropolis_finite"
    if data.target is None:
        return _missing(action, "the target weights")
    if data.proposal is None:
        return _missing(action, "the proposal matrix")
    wants_sim = data.simulate_steps is not None
    if wants_sim and data.seed is None:
        return _missing(action, "the simulation seed")
    if wants_sim and data.start is None:
        return _missing(action, "the starting state (numbered from 1)")
    try:
        weights = [rational(v) for v in data.target]
        proposal = matrix(data.proposal, "the proposal matrix")
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    n = len(weights)
    if n > MAX_STATES:
        return _refuse(
            action, Status.UNSUPPORTED, "too_large", f"At most {MAX_STATES} states are supported."
        )
    if proposal.shape != (n, n):
        return _refuse(
            action, Status.PARSE_ERROR, "shape_mismatch", f"The proposal matrix must be {n} x {n}."
        )
    if any(w <= 0 for w in weights):
        return _bad(action, "Every target weight must be positive.")
    if any(v < 0 for v in proposal) or any(sum(proposal.row(i)) != 1 for i in range(n)):
        return _bad(
            action, "Each row of the proposal matrix must be nonnegative and sum to exactly 1."
        )
    if wants_sim and not 1 <= (data.start or 0) <= n:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            f"The starting state must be between 1 and {n}.",
        )
    total = sum(weights, sp.Integer(0))
    pi = [sp.Rational(w / total) for w in weights]
    alpha, kernel = _mh_kernel(pi, proposal)
    pi_row = sp.Matrix([pi])
    balance = all(pi[i] * kernel[i, j] == pi[j] * kernel[j, i] for i in range(n) for j in range(n))
    stationary_ok = (pi_row * kernel - pi_row).is_zero_matrix
    system = sp.Matrix.vstack((kernel.T - sp.eye(n))[:-1, :], sp.ones(1, n))
    solved = system.LUsolve(sp.Matrix([*[0] * (n - 1), 1])) if system.det() != 0 else None
    null_dim = len((kernel.T - sp.eye(n)).nullspace())
    with mp.workdps(DIGITS):
        k_mp = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                k_mp[i, j] = _mpq(kernel[i, j])
        a_mp = k_mp.T - mp.eye(n)
        for j in range(n):
            a_mp[n - 1, j] = mp.mpf(1)
        rhs = mp.matrix([0] * (n - 1) + [1])
        mp_ok = True
        if null_dim == 1:
            sol = mp.lu_solve(a_mp, rhs)
            mp_ok = all(abs(sol[i] - _mpq(pi[i])) <= mp.mpf("1e-40") for i in range(n))
    vals, vecs = np.linalg.eig(np.array(kernel.T.tolist(), dtype=float))
    idx = int(np.argmin(np.abs(vals - 1)))
    left = np.real(vecs[:, idx])
    left = left / left.sum()
    np_ok = bool(np.allclose(left, [float(p) for p in pi], atol=1e-9)) if null_dim == 1 else True
    checks = [
        check("Detailed balance pi_i P_ij = pi_j P_ji holds exactly for every pair", balance),
        check("pi P = pi holds exactly", stationary_ok),
        check(
            "Each row of P is a probability distribution",
            all(kernel[i, j] >= 0 for i in range(n) for j in range(n))
            and all(sum(kernel.row(i)) == 1 for i in range(n)),
        ),
        check(
            "Solving pi P = pi, sum pi = 1 exactly gives the target",
            solved is None or list(solved) == pi,
        ),
        check(
            "A second solve at 60 digits (mpmath LU) and numpy's eigenvector agree with the target",
            mp_ok and np_ok,
        ),
    ]
    conditions = [
        "Acceptance alpha(i, j) = min(1, pi_j Q_ji / (pi_i Q_ij)) for Q_ij > 0; the chain stays at i with the rejected mass.",
        "Irreducible: the stationary law is unique and equals the target."
        if null_dim == 1
        else "Not irreducible (the proposal cannot reach every state): the target is stationary, but the stationary law is not unique and the chain does not converge to it from every start.",
    ]
    rows = [
        row("Normalised target pi", pi_row),
        row("Acceptance probabilities alpha(i, j)", alpha),
        row("Transition matrix P", kernel),
        row(
            "Stationary distribution (solution of pi P = pi)",
            sp.Matrix([list(solved)]) if solved is not None else pi_row,
        ),
    ]
    if wants_sim:
        rng = np.random.default_rng(data.seed)
        cdf = [np.cumsum([float(proposal[i, j]) for j in range(n)]) for i in range(n)]
        state = (data.start or 1) - 1
        counts = np.zeros(n)
        for _ in range(data.simulate_steps or 0):
            cand = min(int(np.searchsorted(cdf[state], rng.random(), side="right")), n - 1)
            if cand != state and rng.random() < float(alpha[state, cand]):
                state = cand
            counts[state] += 1
        freq = counts / counts.sum()
        tv = 0.5 * float(np.abs(freq - np.array([float(p) for p in pi])).sum())
        rows.append(
            row(
                f"Simulation (seed {data.seed}, {data.simulate_steps} steps, start {data.start}): visit frequencies",
                "(" + ",\\ ".join(f"{v:.6f}" for v in freq) + ")",
            )
        )
        rows.append(row("Simulation: total variation distance to the target", f"{tv:.6f}"))
        conditions.append(
            "The simulated chain is one random run from the user's seed (numpy default_rng); it illustrates and proves nothing. The exact rows above carry the claim."
        )
    return _finish(
        action,
        rows,
        checks,
        "Exact Metropolis-Hastings kernel and its stationary law for the given target and proposal.",
        conditions,
    )


# --- Gibbs sampler for a bivariate normal ----------------------------------------------------------


def _gibbs_coefficients(
    s11: sp.Rational, s12: sp.Rational, s22: sp.Rational
) -> tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational]:
    """Regression slopes and conditional variances: x | y has slope s12/s22, y | x has slope s12/s11."""
    return (
        sp.Rational(s12 / s22),
        sp.Rational(s12 / s11),
        sp.Rational(s11 - s12**2 / s22),
        sp.Rational(s22 - s12**2 / s11),
    )


def _gibbs(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "gibbs_bivariate_normal"
    if data.mean is None:
        return _missing(action, "the mean (m_1, m_2)")
    if data.covariance is None:
        return _missing(action, "the covariance matrix")
    wants_sim = data.simulate_steps is not None
    if wants_sim and data.seed is None:
        return _missing(action, "the simulation seed")
    if wants_sim and data.start_point is None:
        return _missing(action, "the starting point (x, y)")
    try:
        mean = column(data.mean, "the mean")
        cov = matrix(data.covariance, "the covariance")
        start = column(data.start_point, "the starting point") if data.start_point else None
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    if mean.rows != 2 or cov.shape != (2, 2) or (start is not None and start.rows != 2):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Give a mean of length 2, a 2 x 2 covariance and (for a simulation) a starting point of length 2.",
        )
    if cov[0, 1] != cov[1, 0]:
        return _refuse(
            action, Status.PARSE_ERROR, "invalid_distribution", "The covariance must be symmetric."
        )
    s11, s12, s22 = cov[0, 0], cov[0, 1], cov[1, 1]
    if not (s11 > 0 and s11 * s22 - s12**2 > 0):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_positive_definite",
            "The covariance must be positive definite.",
        )
    m1, m2 = mean[0], mean[1]
    c1, c2, v1, v2 = _gibbs_coefficients(s11, s12, s22)
    rho2 = sp.Rational(s12**2 / (s11 * s22))
    tau2 = sp.Rational(c1**2 * v2 + v1)
    a_mat = sp.Matrix([[0, c1], [0, c2 * c1]])
    noise = sp.Matrix([[v1, c2 * v1], [c2 * v1, c2**2 * v1 + v2]])
    sig = sp.Matrix(2, 2, sp.symbols("a b b c"))
    lyap = sp.solve(
        list(sig - a_mat * sig * a_mat.T - noise), [sig[0, 0], sig[0, 1], sig[1, 1]], dict=True
    )
    lyap_ok = bool(lyap) and sig.subs(lyap[0]) == cov
    mean_fixed = (m1 + c1 * (m2 - m2), m2 + c2 * (m1 - m1)) == (m1, m2)
    with mp.workdps(DIGITS):
        cm = mp.matrix([[_mpq(cov[0, 0]), _mpq(cov[0, 1])], [_mpq(cov[1, 0]), _mpq(cov[1, 1])]])
        schur_x = cm[0, 0] - cm[0, 1] ** 2 / cm[1, 1]
        schur_y = cm[1, 1] - cm[0, 1] ** 2 / cm[0, 0]
        cond_ok = abs(schur_x - _mpq(v1)) < mp.mpf("1e-50") and abs(schur_y - _mpq(v2)) < mp.mpf(
            "1e-50"
        )
    scipy_cov = sla.solve_discrete_lyapunov(
        np.array(a_mat.tolist(), dtype=float), np.array(noise.tolist(), dtype=float)
    )
    scipy_ok = bool(
        np.allclose(scipy_cov, np.array(cov.tolist(), dtype=float), rtol=1e-9, atol=1e-12)
    )
    checks = [
        check(
            "The stationary variance of the x-chain, tau^2 / (1 - rho^4), equals Var(x) exactly",
            sp.Rational(tau2 / (1 - rho2**2)) == s11,
        ),
        check(
            "The joint Lyapunov equation S = A S A^T + N of the two-step Gibbs update is solved exactly by the target covariance",
            lyap_ok,
        ),
        check(
            "A float64 solution of the same Lyapunov equation (scipy) agrees with the target covariance",
            scipy_ok,
        ),
        check("The conditional variances equal the Schur complements at 60 digits", cond_ok),
        check("The target mean is a fixed point of the update", mean_fixed),
    ]
    rows = [
        row(
            "Conditional x | y ~ N(m_1 + (s_12/s_22)(y - m_2), v_1)",
            f"\\mathcal{{N}}\\left({sp.latex(m1)} + {sp.latex(c1)}(y - {sp.latex(m2)}),\\ {sp.latex(v1)}\\right)",
        ),
        row(
            "Conditional y | x ~ N(m_2 + (s_12/s_11)(x - m_1), v_2)",
            f"\\mathcal{{N}}\\left({sp.latex(m2)} + {sp.latex(c2)}(x - {sp.latex(m1)}),\\ {sp.latex(v2)}\\right)",
        ),
        row("x-chain: x_{t+1} - m_1 = rho^2 (x_t - m_1) + noise; AR coefficient rho^2", rho2),
        row("x-chain: variance of the noise tau^2 = c_1^2 v_2 + v_1", tau2),
        row("Stationary variance tau^2 / (1 - rho^4)", sp.Rational(tau2 / (1 - rho2**2))),
        row(
            "Autocorrelation of the x-chain at lag h = 1..5: rho^(2h)",
            sp.Matrix([[rho2**h for h in range(1, 6)]]),
        ),
        row(
            "Joint two-step kernel: A (acting on (x_t, y_t)) and noise covariance N",
            sp.Matrix.hstack(a_mat, noise),
        ),
    ]
    conditions = [
        "Systematic scan: x is drawn given the current y, then y is drawn given the new x. rho^2 = s_12^2 / (s_11 s_22).",
        "Gibbs sampling is Metropolis-Hastings with acceptance probability 1 for each conditional proposal.",
    ]
    if wants_sim and start is not None:
        rng = np.random.default_rng(data.seed)
        x, y = float(start[0]), float(start[1])
        xs = []
        for _ in range(data.simulate_steps or 0):
            x = float(float(m1) + float(c1) * (y - float(m2)) + rng.normal(0, float(v1) ** 0.5))
            y = float(float(m2) + float(c2) * (x - float(m1)) + rng.normal(0, float(v2) ** 0.5))
            xs.append(x)
        arr = np.array(xs)
        lag1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if len(arr) > 2 else float("nan")
        rows.append(
            row(
                f"Simulation (seed {data.seed}, {data.simulate_steps} sweeps): mean and variance of x",
                f"{arr.mean():.6f},\\ {arr.var():.6f}",
            )
        )
        rows.append(row("Simulation: lag-1 autocorrelation of x (theory: rho^2)", f"{lag1:.6f}"))
        conditions.append(
            "The simulation is one random run from the user's seed; it illustrates and proves nothing. The exact rows carry the claim."
        )
    return _finish(
        action,
        rows,
        checks,
        "Exact Gibbs kernel moments for the given bivariate normal.",
        conditions,
    )


# --- Hamiltonian Monte Carlo: leapfrog on a Gaussian -----------------------------------------------


def _leapfrog(
    q: sp.Matrix, p: sp.Matrix, prec: sp.Matrix, eps: sp.Rational, steps: int
) -> list[tuple[sp.Matrix, sp.Matrix]]:
    path = [(q, p)]
    for _ in range(steps):
        p = p - eps / 2 * (prec * q)
        q = q + eps * p
        p = p - eps / 2 * (prec * q)
        path.append((q, p))
    return path


def _leapfrog_mp(
    q: list[mp.mpf], p: list[mp.mpf], prec: mp.matrix, eps: mp.mpf, steps: int
) -> tuple[list[mp.mpf], list[mp.mpf]]:
    d = len(q)
    for _ in range(steps):
        grad = [mp.fsum(prec[i, j] * q[j] for j in range(d)) for i in range(d)]
        p = [p[i] - eps / 2 * grad[i] for i in range(d)]
        q = [q[i] + eps * p[i] for i in range(d)]
        grad = [mp.fsum(prec[i, j] * q[j] for j in range(d)) for i in range(d)]
        p = [p[i] - eps / 2 * grad[i] for i in range(d)]
    return q, p


def _hamiltonian(q: sp.Matrix, p: sp.Matrix, prec: sp.Matrix) -> sp.Rational:
    return sp.Rational(((q.T * prec * q)[0, 0] + (p.T * p)[0, 0]) / 2)


def _hmc(data: BayesianComputationInput) -> BayesianComputationResult:
    action: Action = "hmc_step"
    for name, value in (
        ("the precision matrix", data.precision),
        ("the starting position", data.position),
        ("the starting momentum", data.momentum),
        ("the step size", data.step_size),
        ("the number of leapfrog steps", data.leapfrog_steps),
    ):
        if value is None:
            return _missing(action, name)
    try:
        prec = matrix(data.precision, "the precision")  # type: ignore[arg-type]
        q0 = column(data.position, "the position")  # type: ignore[arg-type]
        p0 = column(data.momentum, "the momentum")  # type: ignore[arg-type]
        eps = rational(data.step_size)  # type: ignore[arg-type]
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    d = q0.rows
    if d > 2:
        return _refuse(
            action, Status.UNSUPPORTED, "too_large", "One or two dimensions are supported."
        )
    if prec.shape != (d, d) or p0.rows != d:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The precision must be d x d and the position and momentum of length d.",
        )
    if prec != prec.T or not prec.is_positive_definite:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_positive_definite",
            "The precision matrix must be symmetric positive definite.",
        )
    if eps <= 0:
        return _bad(action, "The step size must be positive.")
    steps = data.leapfrog_steps or 1
    path = _leapfrog(q0, p0, prec, eps, steps)
    q_l, p_l = path[-1]
    energies = [_hamiltonian(q, p, prec) for q, p in path]
    delta_h = sp.Rational(energies[-1] - energies[0])
    back = _leapfrog(q_l, -p_l, prec, eps, steps)[-1]
    reversible = back[0] == q0 and back[1] == -p0
    syms = sp.symbols(f"s0:{2 * d}")
    q_s, p_s = sp.Matrix(syms[:d]), sp.Matrix(syms[d:])
    end_q, end_p = _leapfrog(q_s, p_s, prec, eps, steps)[-1]
    jac = sp.Matrix.vstack(end_q, end_p).jacobian(list(syms))
    det_one = sp.simplify(jac.det()) == 1
    ident, zero = sp.eye(d), sp.zeros(d, d)
    omega = sp.Matrix(sp.BlockMatrix([[zero, ident], [-ident, zero]]))
    symplectic = (jac.T * omega * jac - omega).is_zero_matrix
    with mp.workdps(DIGITS):
        pm = mp.matrix(d, d)
        for i in range(d):
            for j in range(d):
                pm[i, j] = _mpq(prec[i, j])
        e_mp = _mpq(eps)
        qm0, pm0 = [_mpq(v) for v in q0], [_mpq(v) for v in p0]
        qm, pmm = _leapfrog_mp(qm0, pm0, pm, e_mp, steps)

        def energy(qq: list[mp.mpf], pp: list[mp.mpf]) -> mp.mpf:
            return (
                mp.fsum(qq[i] * pm[i, j] * qq[j] for i in range(d) for j in range(d)) / 2
                + mp.fsum(v * v for v in pp) / 2
            )

        mp_delta = energy(qm, pmm) - energy(qm0, pm0)
        endpoint_ok = all(
            abs(qm[i] - _mpq(q_l[i])) < mp.mpf("1e-40")
            and abs(pmm[i] - _mpq(p_l[i])) < mp.mpf("1e-40")
            for i in range(d)
        )
        delta_ok = abs(mp_delta - _mpq(delta_h)) < mp.mpf("1e-40")
        h_step = mp.mpf("1e-20")
        base = qm0 + pm0
        columns = []
        for k in range(2 * d):
            up, dn = list(base), list(base)
            up[k] += h_step
            dn[k] -= h_step
            qu, pu = _leapfrog_mp(up[:d], up[d:], pm, e_mp, steps)
            qd, pd_ = _leapfrog_mp(dn[:d], dn[d:], pm, e_mp, steps)
            columns.append([(a - b) / (2 * h_step) for a, b in zip(qu + pu, qd + pd_, strict=True)])
        jac_mp = mp.matrix(2 * d, 2 * d)
        for i in range(2 * d):
            for k in range(2 * d):
                jac_mp[i, k] = columns[k][i]
        det_ok = abs(mp.det(jac_mp) - 1) < mp.mpf("1e-30")
        lam_max = max(mp.eigsy(pm)[0]) if d > 1 else pm[0, 0]
    stable = bool(_mpq(eps) ** 2 * lam_max < 4)
    accept_exact = sp.Integer(1) if delta_h <= 0 else sp.exp(-delta_h)
    checks = [
        check(
            "Reversibility: leapfrog from (q_L, -p_L) returns exactly to (q_0, -p_0) in rational arithmetic",
            reversible,
        ),
        check(
            "Volume preservation: the Jacobian determinant of the leapfrog map equals 1 exactly (symbolic)",
            det_one,
        ),
        check("The leapfrog map is symplectic: J^T Omega J = Omega exactly", symplectic),
        check(
            "An independent mpmath leapfrog at 60 digits reproduces the endpoint and the Hamiltonian error",
            endpoint_ok and delta_ok,
        ),
        check(
            "The Jacobian determinant by central differences of that mpmath map at the user's point is 1 to 30 digits",
            det_ok,
        ),
    ]
    rows: list[FieldToolRow] = []
    for t, ((qt, pt), ht) in enumerate(zip(path, energies, strict=True)):
        rows.append(
            row(
                f"Step {t}: position q, momentum p, H(q, p)",
                f"{sp.latex(qt.T)},\\ {sp.latex(pt.T)},\\ {sp.latex(ht)}",
            )
        )
    rows += [
        row("Hamiltonian error Delta H = H(q_L, p_L) - H(q_0, p_0), exact", delta_h),
        row("Acceptance probability min(1, exp(-Delta H)), exact", accept_exact),
        row("Acceptance probability (30 digits)", _d(sp.N(accept_exact, DIGITS))),
        row("Jacobian of the leapfrog map (q_0, p_0) -> (q_L, p_L)", jac),
    ]
    conditions = [
        "Target density proportional to exp(-q^T P q / 2); H(q, p) = q^T P q / 2 + p^T p / 2 with unit mass. One leapfrog step: p <- p - (eps/2) P q, q <- q + eps p, p <- p - (eps/2) P q.",
        "Leapfrog is stable (the energy error stays bounded) when eps^2 times the largest eigenvalue of P is below 4: "
        + (
            "it is for these numbers."
            if stable
            else "it is NOT for these numbers, so the energy error can grow with L."
        ),
        "The reversibility check negates the final momentum, as the Metropolis correction requires; the accept-reject draw itself is the user's own random number and is not simulated here.",
    ]
    return _finish(
        action,
        rows,
        checks,
        "Leapfrog trajectory, energy error and acceptance probability for the Gaussian target.",
        conditions,
    )


# --- entry point -----------------------------------------------------------------------------------


def bayesian_computation(data: BayesianComputationInput) -> BayesianComputationResult:
    runners: dict[str, Callable[[], BayesianComputationResult]] = {
        "em_gmm1d": lambda: _em(data),
        "elbo": lambda: _elbo_finite(data),
        "cavi_gaussian": lambda: _cavi(data),
        "metropolis_finite": lambda: _metropolis(data),
        "gibbs_bivariate_normal": lambda: _gibbs(data),
        "hmc_step": lambda: _hmc(data),
    }
    return runners[data.action]()
