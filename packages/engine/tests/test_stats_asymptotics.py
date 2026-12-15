"""Cramér-Rao bound, exponential-family form and delta method of `statistical_model`.

Expected values are written by hand (Casella & Berger, Statistical Inference 2e, secs. 3.4, 5.5 and 7.3;
Lehmann & Casella, Theory of Point Estimation 2e, ch. 1-2). Every check has wrong twins: a sign, a dropped
square, a missing chain-rule factor, a 1e-6 relative error. Nothing is called exact for the delta method.
"""

import pytest
import sympy as sp
from minerva_engine import Engine, StatModelInput, Status
from minerva_engine.stats import asymptotics as asy
from minerva_engine.stats.statmodel import read_model
from minerva_engine.testing import budget_limits

A = {
    "mu": ["real"],
    "sigma": ["positive"],
    "lam": ["positive"],
    "p": ["positive"],
    "n": ["integer", "positive"],
    "x": ["positive"],
    "alpha": ["positive"],
    "beta": ["positive"],
}


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def run(engine: Engine, family: str, parameters: dict[str, str], estimate: str, action: str, **kw):
    kw.setdefault("observation", "x")
    kw.setdefault("sample_size", "n")
    kw.setdefault("iid", True)
    return engine.statistical_model(
        StatModelInput(
            family=family,
            parameters=parameters,
            estimate=[estimate],
            action=action,
            assumptions=A,
            **kw,
        )
    )


def equal(text: str, expected: str, **values: float) -> bool:
    scope = {name: sp.Symbol(name, positive=True) for name in ("lam", "p", "n", "sigma")}
    a, b = sp.sympify(text, locals=scope), sp.sympify(expected, locals=scope)
    point = {scope[k]: v for k, v in values.items()}
    return abs(complex(sp.N((a - b).subs(point)))) < 1e-10


# ---------------------------------------------------------------------------------- Cramér-Rao


@pytest.mark.parametrize(
    ("family", "parameters", "estimate", "function", "bound", "point"),
    [
        # sec. 7.3: Poisson, the sample mean attains lam / n
        ("poisson", {}, "lam", None, "lam/n", {"lam": 1.7, "n": 6}),
        # g(lam) = lam^2: g'^2 / (n I) = 4 lam^2 * lam / n
        ("poisson", {}, "lam", "lam**2", "4*lam**3/n", {"lam": 1.7, "n": 6}),
        # normal variance with the mean known: 2 sigma^4 / n
        ("normal", {"mu": "0"}, "sigma", "sigma**2", "2*sigma**4/n", {"sigma": 1.3, "n": 4}),
        # Bernoulli: p (1 - p) / n
        ("bernoulli", {}, "p", None, "p*(1-p)/n", {"p": 0.3, "n": 5}),
        # exponential mean 1/lam: g' = -1/lam^2, I = n / lam^2
        ("exponential", {}, "lam", "1/lam", "1/(n*lam**2)", {"lam": 2.0, "n": 3}),
    ],
)
def test_cramer_rao_bound_equals_the_hand_derived_value(
    engine, family, parameters, estimate, function, bound, point
) -> None:
    r = run(engine, family, parameters, estimate, "cramer_rao", function=function)
    assert r.status is Status.OK, (r.reason, r.message)
    assert equal(r.expressions["cramer_rao_bound"], bound, **point)
    assert {c.kind for c in r.checks} >= {"information", "derivative", "bound"}
    assert all(c.passed for c in r.checks)


def test_cramer_rao_is_worded_as_a_bound_given_conditions(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "cramer_rao")
    assert r.evidence == "conditional"
    joined = " ".join(r.premises)
    assert "unbiased" in joined and "regularity" in joined and "independent" in joined
    assert (
        "lower bound" in r.message and "whether an estimator attains it is not decided" in r.message
    )


def test_cramer_rao_refuses_a_support_that_depends_on_the_parameter(engine) -> None:
    r = engine.statistical_model(
        StatModelInput(
            family="uniform_0_theta",
            estimate=["theta"],
            action="cramer_rao",
            sample_size="n",
            observation="x",
            iid=True,
            assumptions={"theta": ["positive"], "n": ["integer", "positive"]},
        )
    )
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "regularity_not_satisfied")
    assert not r.expressions


def test_cramer_rao_needs_independence_for_several_observations(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "cramer_rao", iid=None)
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "independence_not_declared")


@pytest.mark.parametrize("function", ["5", "q + 1"])
def test_cramer_rao_refuses_a_function_that_is_constant_or_uses_strangers(engine, function) -> None:
    r = run(engine, "poisson", {}, "lam", "cramer_rao", function=function)
    assert r.status in (Status.UNSUPPORTED, Status.PARSE_ERROR) and not r.expressions


@pytest.mark.parametrize(
    ("function", "wrong", "right"),
    [
        (None, "lam**2/n", "lam/n"),  # a dropped factor
        (None, "-lam/n", "lam/n"),  # a sign
        ("lam**2", "lam/n", "4*lam**3/n"),  # the chain rule forgotten
        ("lam**2", "2*lam**3/n", "4*lam**3/n"),  # derivative not squared
        (None, "lam/n*(1 + 10**(-6))", "lam/n"),  # a one-part-in-a-million error
    ],
)
def test_wrong_bounds_are_rejected_and_the_right_one_accepted(
    engine, function, wrong, right
) -> None:
    bad = run(
        engine, "poisson", {}, "lam", "cramer_rao", function=function, candidate={"bound": wrong}
    )
    assert bad.status is Status.NOT_VERIFIED and not bad.expressions
    good = run(
        engine, "poisson", {}, "lam", "cramer_rao", function=function, candidate={"bound": right}
    )
    assert good.status is Status.OK


def test_the_derivative_check_rejects_a_wrong_derivative() -> None:
    data = StatModelInput(
        family="poisson",
        estimate=["lam"],
        action="cramer_rao",
        sample_size="n",
        observation="x",
        iid=True,
        assumptions=A,
    )
    reading = read_model(data, budget_limits())
    lam = reading.family.symbols["lam"]
    g = lam**2
    assert asy._check_derivative(reading, g, 2 * lam, lam).passed
    assert not asy._check_derivative(reading, g, -2 * lam, lam).passed
    assert not asy._check_derivative(reading, g, 2 * lam * (1 + sp.Rational(1, 10**6)), lam).passed


# ---------------------------------------------------------------------------------- delta method


@pytest.mark.parametrize(
    ("family", "estimate", "function", "variance", "point"),
    [
        # sec. 5.5: P(X = 0) = exp(-lam): lam exp(-2 lam) / n
        ("poisson", "lam", "exp(-lam)", "lam*exp(-2*lam)/n", {"lam": 0.8, "n": 7}),
        # log-odds of a Bernoulli: 1 / (n p (1 - p))
        ("bernoulli", "p", "log(p/(1 - p))", "1/(n*p*(1-p))", {"p": 0.35, "n": 9}),
        # mean 1/lam of an exponential: 1 / (n lam^2)
        ("exponential", "lam", "1/lam", "1/(n*lam**2)", {"lam": 1.9, "n": 4}),
    ],
)
def test_delta_method_variance_is_hand_derived(
    engine, family, estimate, function, variance, point
) -> None:
    r = run(engine, family, {}, estimate, "delta_method", function=function)
    assert r.status is Status.OK, (r.reason, r.message)
    assert equal(r.expressions["asymptotic_variance"], variance, **point)
    assert all(c.passed for c in r.checks)


def test_delta_method_is_never_called_exact(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "delta_method", function="exp(-lam)")
    assert "asymptotic (large n), not exact" in r.message
    assert any("asymptotic (large n), not exact" in s.title for s in r.steps)
    assert any("not an exact variance" in p for p in r.premises)
    assert r.evidence == "conditional"
    assert not any(c.latex and "exact" in c.latex for c in r.conditions)


def test_delta_method_needs_the_users_function_and_a_sample_size(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "delta_method")
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "parameter_missing")
    r = run(engine, "poisson", {}, "lam", "delta_method", function="exp(-lam)", sample_size=None)
    assert (r.status, r.reason) == (Status.PARSE_ERROR, "sample_size_invalid")


def test_delta_method_reports_whether_g_prime_is_nonzero(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "delta_method", function="exp(-lam)")
    (condition,) = [c for c in r.conditions if "neq 0" in c.latex]
    assert condition.established  # -exp(-lam) is provably nonzero
    r = run(engine, "normal", {"sigma": "1"}, "mu", "delta_method", function="mu**2")
    (condition,) = [c for c in r.conditions if "neq 0" in c.latex]
    assert not condition.established  # 2 mu vanishes at mu = 0: the limit is degenerate there


@pytest.mark.parametrize("wrong", ["lam*exp(-lam)/n", "-lam*exp(-2*lam)/n", "lam*exp(-2*lam)"])
def test_wrong_delta_method_variances_are_rejected(engine, wrong) -> None:
    r = run(
        engine,
        "poisson",
        {},
        "lam",
        "delta_method",
        function="exp(-lam)",
        candidate={"bound": wrong},
    )
    assert r.status is Status.NOT_VERIFIED and not r.expressions


# ---------------------------------------------------------------------------------- exponential family


def test_the_poisson_pieces_are_the_textbook_ones(engine) -> None:
    r = run(engine, "poisson", {}, "lam", "exponential_family")
    assert r.status is Status.OK
    e = r.expressions
    assert (e["eta"], e["T"], e["A"], e["h"]) == ("log(lam)", "x", "lam", "1/factorial(x)")
    assert e["sufficient_statistic"] == "Sum(x[i], (i, 1, n))"
    assert {c.kind for c in r.checks} == {"density_representation", "log_partition"}
    assert all(c.passed for c in r.checks)


@pytest.mark.parametrize(
    ("family", "parameters", "estimate", "eta", "a"),
    [
        ("normal", {"sigma": "sigma"}, "mu", "mu/sigma**2", "mu**2/(2*sigma**2)"),
        ("exponential", {}, "lam", "-lam", "-log(lam)"),
        ("gamma", {"alpha": "alpha"}, "beta", "-beta", "-alpha*log(beta)"),
        ("weibull", {"k": "2"}, "lam", "-1/lam**2", "2*log(lam)"),
        ("laplace", {"mu": "0"}, "b", "-1/b", "log(b)"),
    ],
)
def test_natural_parameter_and_log_partition(engine, family, parameters, estimate, eta, a) -> None:
    r = run(engine, family, parameters, estimate, "exponential_family")
    assert r.status is Status.OK, (r.reason, r.message)
    scope = {n: sp.Symbol(n, positive=True) for n in ("sigma", "lam", "alpha", "beta", "b")}
    scope["mu"] = sp.Symbol("mu", real=True)
    for key, expected in (("eta", eta), ("A", a)):
        assert (
            sp.simplify(
                sp.sympify(r.expressions[key], locals=scope) - sp.sympify(expected, locals=scope)
            )
            == 0
        )


@pytest.mark.parametrize(
    ("family", "parameters", "estimate"),
    [
        ("cauchy", {"scale": "1"}, "loc"),
        ("student_t", {"loc": "0", "scale": "1"}, "nu"),
        ("weibull", {"lam": "1"}, "k"),
        ("laplace", {"b": "1"}, "mu"),
        ("negative_binomial", {"p": "1/2"}, "r"),
    ],
)
def test_families_that_are_not_exponential_are_refused_with_a_reason(
    engine, family, parameters, estimate
) -> None:
    r = run(engine, family, parameters, estimate, "exponential_family")
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "not_exponential_family")
    assert r.message and not r.expressions


def test_a_uniform_on_zero_theta_is_not_exponential(engine) -> None:
    r = engine.statistical_model(
        StatModelInput(
            family="uniform_0_theta",
            estimate=["theta"],
            action="exponential_family",
            assumptions={"theta": ["positive"]},
        )
    )
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "not_exponential_family")
    assert "support" in r.message


def test_a_ratio_of_coefficients_that_depends_on_theta_is_not_one_statistic(engine) -> None:
    # sigma unknown AND a mean that is a function of sigma would give two statistics: split_log_density refuses
    x, s = sp.symbols("x s", positive=True)
    with pytest.raises(Exception) as caught:
        asy.split_log_density(-(x**2) / s + x * sp.log(s), x, s)
    assert "not_exponential" in str(getattr(caught.value, "reason", "")) or "ratio" in str(
        caught.value
    )


def test_normal_variance_with_a_symbolic_mean_uses_one_statistic(engine) -> None:
    r = run(engine, "normal", {"mu": "mu"}, "sigma", "exponential_family")
    assert r.status is Status.OK
    assert sp.simplify(sp.sympify(r.expressions["eta"]) + 1 / (2 * sp.Symbol("sigma") ** 2)) == 0


def _pieces(engine):
    data = StatModelInput(
        family="poisson", estimate=["lam"], action="exponential_family", assumptions=A
    )
    reading = read_model(data, budget_limits())
    lam = reading.family.symbols["lam"]
    x = sp.Symbol("x", **reading.family.observation)
    return data, reading, lam, x, (1 / sp.factorial(x), sp.log(lam), x, lam)


def test_the_representation_check_rejects_wrong_pieces(engine) -> None:
    data, reading, _lam, x, (h, eta, t, a) = _pieces(engine)
    assert asy.verify_representation(reading, data, x, (h, eta, t, a)).passed
    assert not asy.verify_representation(reading, data, x, (h, -eta, t, a)).passed  # a sign
    assert not asy.verify_representation(reading, data, x, (h, eta, t, a + 1)).passed  # a constant
    assert not asy.verify_representation(
        reading, data, x, (h, eta, t, a * (1 + sp.Rational(1, 10**6)))
    ).passed
    assert not asy.verify_representation(
        reading, data, x, (2 * h, eta, t, a)
    ).passed  # a dropped factor


def test_the_log_partition_check_rejects_wrong_pieces(engine) -> None:
    data, reading, lam, x, (h, eta, t, a) = _pieces(engine)
    assert asy.verify_log_partition(reading, data, x, lam, (h, eta, t, a)).passed
    assert not asy.verify_log_partition(reading, data, x, lam, (h, eta, 2 * t, a)).passed
    assert not asy.verify_log_partition(reading, data, x, lam, (h, eta, t, a**2)).passed
    assert not asy.verify_log_partition(
        reading, data, x, lam, (h, eta, t, a * (1 + sp.Rational(1, 10**6)))
    ).passed


def test_function_symbols_are_read_through_the_safe_parser() -> None:
    # g is parsed, never evaluated: an attempt at code is a parse error, not an execution
    r = Engine(budget_limits(max_concurrency=2)).statistical_model(
        StatModelInput(
            family="poisson",
            estimate=["lam"],
            action="cramer_rao",
            sample_size="n",
            observation="x",
            iid=True,
            function="__import__('os').system('true')",
            assumptions=A,
        )
    )
    assert r.status is not Status.OK and not r.expressions
