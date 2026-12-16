"""The families added in part A1: exponential, geometric, negative binomial, lognormal, Student t,
chi-squared, Weibull and Laplace.

Expected values are written by hand from closed forms (Casella & Berger, Statistical Inference 2e, appendix
"Table of common distributions"; Johnson, Kotz & Balakrishnan, Continuous Univariate Distributions), never
read back from the engine. Every wrong twin must be rejected by the independent check.
"""

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Engine, StatModelInput, Status
from minerva_engine.stats.families import FAMILIES
from minerva_engine.stats.numeric import Numeric
from minerva_engine.testing import budget_limits

NEW = (
    "exponential",
    "geometric",
    "negative_binomial",
    "lognormal",
    "student_t",
    "chi_squared",
    "weibull",
    "laplace",
)
A = {
    "mu": ["real"],
    "sigma": ["positive"],
    "lam": ["positive"],
    "p": ["positive"],
    "r": ["integer", "positive"],
    "k": ["positive"],
    "nu": ["positive"],
    "b": ["positive"],
    "n": ["integer", "positive"],
    "x": ["positive"],
}


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def run(engine: Engine, family: str, parameters: dict[str, str], **kw):
    return engine.statistical_model(
        StatModelInput(family=family, parameters=parameters, assumptions=A, **kw)
    )


def moments(engine: Engine, family: str, parameters: dict[str, str]) -> dict[str, sp.Expr]:
    r = run(engine, family, parameters, action="moments")
    assert r.status is Status.OK, (r.reason, r.message)
    assert all(c.passed for c in r.checks)
    return {
        k: sp.sympify(v, locals={"lam": sp.Symbol("lam", positive=True)})
        for k, v in r.moments.items()
    }


def same(a: sp.Expr, b: sp.Expr, subs: dict[str, float]) -> bool:
    values = {s: subs[s.name] for s in (a.free_symbols | b.free_symbols)}
    return abs(complex(sp.N(a.subs(values))) - complex(sp.N(b.subs(values)))) < 1e-9


def test_every_new_family_is_registered_with_normalised_density() -> None:
    for name in NEW:
        family = FAMILIES[name]
        exprs = {
            p.name: sp.Rational(3, 4)
            if p.constraint == "unit_open"
            else sp.Integer(3)
            if p.constraint == "positive_integer"
            else (sp.Rational(5, 2) if p.constraint == "positive" else sp.Rational(1, 2))
            for p in family.params(None)
        }
        total, _ = Numeric(family, None, exprs).moment(0)
        assert abs(total - 1) < mp.mpf(10) ** -8, name


@pytest.mark.parametrize(
    ("family", "parameters", "mean", "variance", "point"),
    [
        # exponential with rate lam: 1/lam, 1/lam^2
        ("exponential", {"lam": "lam"}, "1/lam", "1/lam**2", {"lam": 2.5}),
        # geometric on 1, 2, ...: 1/p, (1-p)/p^2
        ("geometric", {"p": "p"}, "1/p", "(1-p)/p**2", {"p": 0.3}),
        # failures before the r-th success: r(1-p)/p, r(1-p)/p^2
        (
            "negative_binomial",
            {"r": "r", "p": "p"},
            "r*(1-p)/p",
            "r*(1-p)/p**2",
            {"r": 3, "p": 0.4},
        ),
        # lognormal: exp(mu + s^2/2), (exp(s^2) - 1) exp(2 mu + s^2)
        (
            "lognormal",
            {"mu": "mu", "sigma": "sigma"},
            "exp(mu + sigma**2/2)",
            "(exp(sigma**2) - 1)*exp(2*mu + sigma**2)",
            {"mu": 0.3, "sigma": 0.7},
        ),
        # chi-squared: k, 2k
        ("chi_squared", {"k": "k"}, "k", "2*k", {"k": 3.5}),
        # Weibull: lam Gamma(1 + 1/k), lam^2 (Gamma(1 + 2/k) - Gamma(1 + 1/k)^2)
        (
            "weibull",
            {"k": "k", "lam": "lam"},
            "lam*gamma(1 + 1/k)",
            "lam**2*(gamma(1 + 2/k) - gamma(1 + 1/k)**2)",
            {"k": 1.5, "lam": 2.0},
        ),
        # Laplace: mu, 2 b^2
        ("laplace", {"mu": "mu", "b": "b"}, "mu", "2*b**2", {"mu": 0.5, "b": 1.5}),
    ],
)
def test_moments_equal_the_textbook_closed_forms(
    engine, family, parameters, mean, variance, point
) -> None:
    got = moments(engine, family, parameters)
    scope = {n: sp.Symbol(n, positive=True) for n in ("p", "r", "k", "b", "sigma", "lam")}
    scope["mu"] = sp.Symbol("mu", real=True)
    for name, text in (("mean", mean), ("variance", variance)):
        expected = sp.sympify(text, locals=scope)
        assert same(sp.sympify(str(got[name]), locals=scope), expected, point), (family, name)


def test_student_t_numeric_degrees_of_freedom() -> None:
    engine = Engine(budget_limits(max_concurrency=2))
    r = run(engine, "student_t", {"nu": "5"}, action="moments")
    # Casella & Berger: mean 0 (nu > 1) and variance nu/(nu - 2) = 5/3 (nu > 2)
    assert r.status is Status.OK
    assert (r.moments["mean"], r.moments["variance"]) == ("0", "5/3")
    scaled = run(engine, "student_t", {"nu": "5", "loc": "1", "scale": "2"}, action="moments")
    assert (scaled.moments["mean"], scaled.moments["variance"]) == ("1", "20/3")


@pytest.mark.parametrize(
    ("family", "parameters"),
    [
        ("student_t", {"nu": "nu"}),  # nu > 2 cannot be declared: the variance may not exist
        ("student_t", {"nu": "2"}),  # variance infinite
        ("student_t", {"nu": "1"}),  # Cauchy: no mean
    ],
)
def test_moments_that_do_not_exist_are_refused_never_given(engine, family, parameters) -> None:
    r = run(engine, family, parameters, action="moments")
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "convergence_not_established")
    assert not r.moments


def test_the_lognormal_mgf_is_not_derived(engine) -> None:
    # the lognormal moment generating function does not exist for t > 0; no formula may be shown
    r = run(engine, "lognormal", {"mu": "0", "sigma": "1"}, action="mgf")
    assert r.status is Status.UNSUPPORTED and not r.expressions


@pytest.mark.parametrize(
    ("family", "wrong"),
    [
        ("lognormal", "exp(mu + sigma**2)"),
        ("weibull", "lam*gamma(1/k)"),
        ("exponential", "lam"),
        ("laplace", "mu + b"),
    ],
)
def test_wrong_candidate_moments_are_rejected(engine, family, wrong) -> None:
    parameters = {
        "lognormal": {"mu": "mu", "sigma": "sigma"},
        "weibull": {"k": "k", "lam": "lam"},
        "exponential": {"lam": "lam"},
        "laplace": {"mu": "mu", "b": "b"},
    }[family]
    r = run(engine, family, parameters, action="moments", candidate={"moment:mean": wrong})
    assert r.status is Status.NOT_VERIFIED and not r.moments


def test_a_one_part_in_a_million_error_is_rejected(engine) -> None:
    r = run(
        engine,
        "chi_squared",
        {"k": "k"},
        action="moments",
        candidate={"moment:mean": "k*(1+10**(-6))"},
    )
    assert r.status is Status.NOT_VERIFIED


def test_conventions_are_stated_in_the_titles() -> None:
    assert "1, 2" in FAMILIES["geometric"].title
    assert (
        "failures" in FAMILIES["negative_binomial"].title
        and "r-th success" in FAMILIES["negative_binomial"].title
    )


@pytest.mark.parametrize(
    ("family", "parameters", "estimate", "expected"),
    [
        ("exponential", {}, "lam", "n/Sum(x[i], (i, 1, n))"),
        ("geometric", {}, "p", "n/Sum(x[i], (i, 1, n))"),
        ("negative_binomial", {"r": "3"}, "p", "3*n/(3*n + Sum(x[i], (i, 1, n)))"),
        ("weibull", {"k": "2"}, "lam", "sqrt(Sum(x[i]**2, (i, 1, n)))/sqrt(n)"),
    ],
)
def test_estimators_follow_the_closed_forms(engine, family, parameters, estimate, expected) -> None:
    r = run(
        engine,
        family,
        parameters,
        action="mle",
        estimate=[estimate],
        observation="x",
        sample_size="n",
        iid=True,
    )
    assert r.status is Status.OK and r.estimates[0].text == expected
    assert all(c.passed for c in r.checks)


def test_a_score_equation_without_a_closed_form_is_a_refusal_not_an_exception(engine) -> None:
    r = run(
        engine,
        "chi_squared",
        {},
        action="mle",
        estimate=["k"],
        observation="x",
        sample_size="n",
        iid=True,
    )
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "no_closed_form") and not r.estimates


@pytest.mark.parametrize(
    ("family", "parameters", "estimate", "expected"),
    [
        ("exponential", {}, "lam", "1/lam**2"),
        ("geometric", {}, "p", "1/(p**2*(1 - p))"),
        ("weibull", {"k": "3"}, "lam", "9/lam**2"),
    ],
)
def test_fisher_information_of_the_new_families(
    engine, family, parameters, estimate, expected
) -> None:
    r = run(engine, family, parameters, action="fisher_information", estimate=[estimate])
    assert r.status is Status.OK
    scope = {"p": sp.Symbol("p", positive=True), "lam": sp.Symbol("lam", positive=True)}
    got = sp.sympify(r.matrix_text[0][0].replace("lam", "lam"), locals=scope)
    assert sp.simplify(got - sp.sympify(expected, locals=scope)) == 0


def test_fisher_information_wrong_candidate_is_rejected(engine) -> None:
    r = run(
        engine,
        "exponential",
        {},
        action="fisher_information",
        estimate=["lam"],
        candidate={"matrix[0][0]": "1/lam"},
    )
    assert r.status is Status.NOT_VERIFIED


def test_chi_squared_information_is_a_trigamma(engine) -> None:
    r = run(engine, "chi_squared", {}, action="fisher_information", estimate=["k"])
    assert r.status is Status.OK and "polygamma(1, k/2)/4" in r.matrix_text[0][0]


@pytest.mark.parametrize(
    ("family", "estimate", "parameters"),
    [
        ("student_t", "nu", {"loc": "0", "scale": "1"}),
        ("laplace", "mu", {"b": "1"}),
        ("lognormal", "sigma", {"mu": "0"}),
    ],
)
def test_information_without_a_closed_form_is_refused(engine, family, estimate, parameters) -> None:
    r = run(engine, family, parameters, action="fisher_information", estimate=[estimate])
    assert r.status is Status.UNSUPPORTED and r.reason == "no_closed_form" and r.matrix_text is None


def test_conjugate_posteriors_of_the_new_families(engine) -> None:
    prior = {"family": "gamma", "parameters": {"alpha": "2", "beta": "3"}}
    r = engine.statistical_model(
        StatModelInput(
            family="exponential",
            parameters={},
            observation="x",
            sample_size="n",
            iid=True,
            estimate=["lam"],
            prior=prior,
            action="posterior",
            assumptions=A,
        )
    )
    assert r.status is Status.OK and r.posterior.family == "gamma"
    # Gelman et al., ch. 2: shape alpha + n, rate beta + sum x
    assert r.posterior.parameters == {"alpha": "n + 2", "beta": "Sum(x[i], (i, 1, n)) + 3"}
    r2 = engine.statistical_model(
        StatModelInput(
            family="geometric",
            parameters={},
            observation="x",
            sample_size="n",
            iid=True,
            estimate=["p"],
            prior={"family": "beta", "parameters": {"alpha": "2", "beta": "3"}},
            action="posterior",
            assumptions=A,
        )
    )
    assert r2.posterior.parameters == {"alpha": "n + 2", "beta": "-n + Sum(x[i], (i, 1, n)) + 3"}
