"""Complete statistical derivations: maximum likelihood, Fisher information, Bayesian updates."""

import pytest
import sympy as sp
from minerva_engine import Engine, StatModelInput, Status, parse_text
from minerva_engine.indexed.instantiate import verify_equal_indexed
from minerva_engine.testing import budget_limits

DATA = {
    "n": ["integer", "positive"],
    "x": ["real"],
    "v": ["positive"],
    "sigma": ["positive"],
    "mu": ["real"],
}


@pytest.fixture(scope="module")
def engine() -> Engine:
    # These tests check the answers, not the latency. The product's sandbox limit is 10 s and the slowest
    # derivation here takes about 4 s on a developer machine, but a CI runner is several times slower and
    # shares its CPUs between three workers, so a 10 s limit turned a correct answer into `resource_limit`
    # (the same test failed on CI three times while passing in 4 s locally). The time a derivation needs is
    # measured by `python -m minerva_knowledge stat-benchmark`, not here.
    return Engine(budget_limits(max_concurrency=2))


def mle(engine, family, estimate, parameters=None, parametrization=None, assumptions=None, **kw):
    return engine.statistical_model(
        StatModelInput(
            family=family,
            parametrization=parametrization,
            parameters=parameters or {},
            observation="x",
            sample_size=kw.pop("sample_size", "n"),
            iid=kw.pop("iid", True),
            estimate=estimate,
            action=kw.pop("action", "mle"),
            assumptions=assumptions or DATA,
            **kw,
        )
    )


def same(text: str, expected: str, **assumptions: list[str]) -> bool:
    a = {**DATA, **assumptions}
    return verify_equal_indexed(
        parse_text(text, a, allow_sums=True), parse_text(expected, a, allow_sums=True)
    ).passed


# ---------------------------------------------------------------------------------- maximum likelihood


def test_gaussian_mean_with_known_variance(engine) -> None:
    r = mle(engine, "normal", ["mu"], {"v": "v"}, "variance")
    assert r.status is Status.OK and r.evidence == "conditional"
    (mu,) = r.estimates
    assert same(mu.text, "Sum(x[i], (i, 1, n))/n")
    assert (mu.optimum, mu.optimum_evidence) == ("global", "proved")
    assert "the observations are independent and identically distributed" in r.premises
    assert all(c.passed for c in r.checks)


def test_gaussian_mean_and_variance_with_denominator_n(engine) -> None:
    r = mle(engine, "normal", ["mu", "v"], parametrization="variance")
    assert r.status is Status.OK
    mu, v = r.estimates
    assert same(mu.text, "Sum(x[i], (i, 1, n))/n")
    assert same(v.text, "Sum((x[i] - Sum(x[j], (j, 1, n))/n)**2, (i, 1, n))/n")
    assert not same(v.text, "Sum((x[i] - Sum(x[j], (j, 1, n))/n)**2, (i, 1, n))/(n - 1)")
    # the joint log-likelihood is not concave: only a local maximum, never "global"
    assert {e.optimum for e in r.estimates} == {"local"}
    assert v.admissible_if and not v.admissible_if[0].established  # a condition on the data


def test_bernoulli_proportion_is_global_and_names_the_boundary(engine) -> None:
    r = mle(engine, "bernoulli", ["p"], assumptions={"n": ["integer", "positive"]})
    assert r.status is Status.OK
    (p,) = r.estimates
    assert same(p.text, "Sum(x[i], (i, 1, n))/n")
    assert (p.optimum, p.optimum_evidence) == ("global", "proved")
    assert p.admissible_if and p.admissible_if[0].latex.startswith("0 <")


@pytest.mark.parametrize(
    ("data", "reason"),
    [(["0", "0", "0"], "candidate_inadmissible"), (["1", "1"], "candidate_inadmissible")],
)
def test_a_bernoulli_sample_without_both_outcomes_has_no_mle(engine, data, reason) -> None:
    r = engine.statistical_model(
        StatModelInput(
            family="bernoulli",
            observation="x",
            sample_size=str(len(data)),
            iid=True,
            estimate=["p"],
            action="mle",
            data=data,
        )
    )
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, reason) and not r.estimates


def test_concrete_data_give_a_number(engine) -> None:
    r = engine.statistical_model(
        StatModelInput(
            family="bernoulli",
            observation="x",
            sample_size="4",
            iid=True,
            estimate=["p"],
            action="mle",
            data=["1", "0", "1", "1"],
        )
    )
    assert r.status is Status.OK and r.estimates[0].text == "3/4"


def test_the_likelihood_of_several_observations_needs_independence(engine) -> None:
    r = mle(engine, "normal", ["mu"], {"v": "v"}, "variance", iid=None)
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "independence_not_declared")
    assert not r.estimates


def test_a_family_whose_support_depends_on_the_parameter_has_no_score(engine) -> None:
    r = mle(
        engine,
        "uniform_0_theta",
        ["theta"],
        assumptions={"n": ["integer", "positive"], "x": ["positive"]},
    )
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "regularity_not_satisfied")


@pytest.mark.parametrize(
    ("estimate", "wrong"),
    [
        (["mu"], {"estimate:mu": "Sum(x[i], (i, 1, n))/(n + 1)"}),
        (["mu"], {"estimate:mu": "x[1]"}),
        (["mu"], {"estimate:mu": "Sum(x[i], (i, 1, n))/n + 1/1000000"}),
        (
            ["mu", "v"],
            {
                "estimate:mu": "Sum(x[i], (i, 1, n))/n",
                "estimate:v": "Sum((x[i] - Sum(x[j], (j, 1, n))/n)**2, (i, 1, n))/(n - 1)",
            },
        ),
        (
            ["mu", "v"],
            {
                "estimate:mu": "Sum(x[i], (i, 1, n))/n",
                "estimate:v": "Sum((x[i] - mu)**2, (i, 1, n))/n",
            },
        ),  # mu unknown
    ],
)
def test_wrong_estimators_are_rejected(engine, estimate, wrong) -> None:
    r = mle(
        engine,
        "normal",
        estimate,
        {"v": "v"} if estimate == ["mu"] else None,
        "variance",
        candidate=wrong,
    )
    assert r.status is Status.NOT_VERIFIED and not r.estimates


def test_the_right_estimator_is_accepted_as_a_candidate(engine) -> None:
    r = mle(
        engine,
        "normal",
        ["mu"],
        {"v": "v"},
        "variance",
        candidate={"estimate:mu": "Sum(x[i], (i, 1, n))/n"},
    )
    assert r.status is Status.OK


def test_the_log_likelihood_and_the_score_are_checked_against_a_direct_sum(engine) -> None:
    ll = mle(engine, "normal", ["mu", "v"], parametrization="variance", action="log_likelihood")
    assert (
        ll.status is Status.OK
        and "loglik" in ll.expressions
        and ll.checks
        and all(c.passed for c in ll.checks)
    )
    sc = mle(engine, "normal", ["mu", "v"], parametrization="variance", action="score")
    assert sc.status is Status.OK and set(sc.expressions) == {"loglik", "score:mu", "score:v"}
    # the score for mu is (sum x - n mu) / v
    assert same(sc.expressions["score:mu"], "(Sum(x[i], (i, 1, n)) - n*mu)/v")


# ---------------------------------------------------------------------------------- Fisher information


def fisher(engine, family, estimate, parameters=None, **kw):
    return engine.statistical_model(
        StatModelInput(
            family=family,
            parameters=parameters or {},
            estimate=estimate,
            action="fisher_information",
            assumptions={
                "mu": ["real"],
                "sigma": ["positive"],
                "p": ["positive"],
                "lam": ["positive"],
                "n": ["integer", "positive"],
            },
            **kw,
        )
    )


def test_normal_information_for_the_mean_and_the_standard_deviation(engine) -> None:
    r = fisher(engine, "normal", ["mu", "sigma"])
    assert r.status is Status.OK
    assert r.matrix_text == [["sigma**(-2)", "0"], ["0", "2/sigma**2"]] or r.matrix_text == [
        ["1/sigma**2", "0"],
        ["0", "2/sigma**2"],
    ]
    assert all(c.passed for c in r.checks)


def test_information_is_additive_over_independent_observations_and_says_so(engine) -> None:
    r = fisher(engine, "normal", ["mu", "sigma"], sample_size="n", iid=True)
    assert r.status is Status.OK and r.evidence == "conditional" and r.premises
    refused = fisher(engine, "normal", ["mu", "sigma"], sample_size="n")
    assert (refused.status, refused.reason) == (
        Status.CONDITIONS_NOT_SATISFIED,
        "independence_not_declared",
    )


def test_non_regular_and_non_polynomial_cases_are_refused_not_guessed(engine) -> None:
    uniform = engine.statistical_model(
        StatModelInput(
            family="uniform_0_theta",
            estimate=["theta"],
            action="fisher_information",
            assumptions={"theta": ["positive"]},
        )
    )
    assert (uniform.status, uniform.reason) == (Status.UNSUPPORTED, "regularity_not_satisfied")
    # the Hessian of the Cauchy location is rational in x: its expectation needs moments that do not exist
    cauchy = engine.statistical_model(
        StatModelInput(
            family="cauchy",
            estimate=["loc"],
            parameters={"scale": "scale"},
            action="fisher_information",
            assumptions={"loc": ["real"], "scale": ["positive"]},
        )
    )
    assert (cauchy.status, cauchy.reason) == (Status.UNSUPPORTED, "no_closed_form")


def test_a_constant_hessian_needs_no_moments_the_gamma_shape_has_the_trigamma_information(
    engine,
) -> None:
    r = engine.statistical_model(
        StatModelInput(
            family="gamma",
            estimate=["alpha"],
            parameters={"beta": "beta"},
            action="fisher_information",
            assumptions={"alpha": ["positive"], "beta": ["positive"]},
        )
    )
    assert r.status is Status.OK and r.matrix_text == [["polygamma(1, alpha)"]]
    assert all(c.passed for c in r.checks)


@pytest.mark.parametrize(
    "wrong",
    [
        [["1/sigma**2", "0"], ["0", "1/sigma**2"]],  # I(sigma) is 2/sigma^2
        [["1/sigma**2", "1/sigma"], ["1/sigma", "2/sigma**2"]],  # mean and scale are orthogonal
        [["1/sigma**2", "0"], ["0", "2/sigma**2 + 1/1000000"]],
        [["1/sigma", "0"], ["0", "2/sigma"]],
    ],
)
def test_wrong_information_matrices_are_rejected(engine, wrong) -> None:
    candidate = {f"matrix[{i}][{j}]": wrong[i][j] for i in range(2) for j in range(2)}
    r = fisher(engine, "normal", ["mu", "sigma"], candidate=candidate)
    assert r.status is Status.NOT_VERIFIED and r.matrix_text is None


def test_a_refuted_matrix_stops_at_the_first_disagreement_and_a_right_one_runs_every_point(
    engine,
) -> None:
    def candidate(m):
        return {f"matrix[{i}][{j}]": m[i][j] for i in range(2) for j in range(2)}

    wrong = fisher(
        engine,
        "normal",
        ["mu", "sigma"],
        candidate=candidate([["1/sigma**2", "0"], ["0", "1/sigma**2"]]),
    )
    form, mean = wrong.checks
    assert wrong.status is Status.NOT_VERIFIED and wrong.matrix_text is None
    assert form.points_checked < 3 and not form.passed and form.points_agreed < form.points_checked
    assert not mean.passed and "not completed" in mean.note  # never reported as a failed mean check

    right = fisher(
        engine,
        "normal",
        ["mu", "sigma"],
        candidate=candidate([["1/sigma**2", "0"], ["0", "2/sigma**2"]]),
    )
    assert right.status is Status.OK
    assert all(c.passed and c.points_checked >= 3 for c in right.checks)


# ---------------------------------------------------------------------------------- posteriors


def posterior(engine, family, estimate, prior, parameters=None, **kw):
    return engine.statistical_model(
        StatModelInput(
            family=family,
            parameters=parameters or {},
            estimate=estimate,
            prior=prior,
            action="posterior",
            assumptions={
                "n": ["integer", "positive"],
                "k": ["integer", "nonnegative"],
                "alpha": ["positive"],
                "beta": ["positive"],
                "x": ["nonnegative"],
            },
            **kw,
        )
    )


def test_beta_binomial_by_matching_the_kernel(engine) -> None:
    r = posterior(
        engine,
        "binomial",
        ["p"],
        {"family": "beta", "parameters": {"alpha": "alpha", "beta": "beta"}},
        {"n": "n"},
        observation="k",
    )
    assert r.status is Status.OK and r.posterior is not None and r.posterior.family == "beta"
    got = {
        k: parse_text(v, {"n": ["integer", "positive"]}) for k, v in r.posterior.parameters.items()
    }
    want = {
        "alpha": parse_text("alpha + k", {"n": ["integer", "positive"]}),
        "beta": parse_text("beta + n - k", {"n": ["integer", "positive"]}),
    }
    assert all(sp.simplify(got[k] - want[k]) == 0 for k in want)
    assert all(c.passed for c in r.checks) and r.evidence == "identity"
    assert any("prior" in p for p in r.premises)  # the prior is an assumption, said so
    assert r.posterior.dropped_factors_latex  # the factor that does not depend on p was recorded


@pytest.mark.parametrize(
    ("parameter", "parametrization", "prior_transform", "family", "density", "support"),
    [
        (
            "v",
            "variance",
            None,
            "inverse_gamma",
            r"\frac{256 \mathrm{e}^{- \frac{8}{v}}}{v^{4}}",
            "v > 0",
        ),
        (
            "sigma",
            "sd",
            "sqrt",
            "sqrt_inverse_gamma",
            r"\frac{512 \mathrm{e}^{- \frac{8}{\sigma^{2}}}}{\sigma^{7}}",
            r"\sigma > 0",
        ),
    ],
)
def test_normal_variance_and_scale_posteriors(
    engine, parameter, parametrization, prior_transform, family, density, support
) -> None:
    result = posterior(
        engine,
        "normal",
        [parameter],
        {
            "family": "inverse_gamma",
            "parametrization": prior_transform,
            "parameters": {"alpha": "2", "beta": "3"},
        },
        {"mu": "0"},
        parametrization=parametrization,
        data=["1", "3"],
        iid=True,
    )
    assert result.status is Status.OK and result.posterior is not None
    assert (result.posterior.parameter, result.posterior.family) == (parameter, family)
    assert result.posterior.parameters == {"alpha": "3", "beta": "8"}
    assert result.posterior.density_latex == density
    assert result.posterior.support_latex == support
    expected_checks = 4 if parameter == "v" else 2
    assert len(result.checks) == expected_checks and all(c.passed for c in result.checks)
    if parameter == "v":
        (marginal,) = result.posterior.marginals
        assert (marginal.parameter, marginal.family) == ("sigma", "sqrt_inverse_gamma")
        assert marginal.parameters == {"alpha": "3", "beta": "8"}
        assert (
            marginal.density_latex == r"\frac{512 \mathrm{e}^{- \frac{8}{\sigma^{2}}}}{\sigma^{7}}"
        )
        assert marginal.support_latex == r"\sigma > 0"
        endpoint = marginal.right_limit_at_zero_latex
    else:
        endpoint = result.posterior.right_limit_at_zero_latex
    assert endpoint == r"\lim_{\sigma\to 0^+}f_{\sigma}(\sigma)=0"
    assert any(step.after_latex == endpoint for step in result.steps)


def test_sigma_limit_does_not_claim_zero_for_a_wrong_divergent_density() -> None:
    from minerva_engine.stats.posterior import _sigma_right_limit

    sigma = sp.Symbol("sigma", positive=True)
    assert _sigma_right_limit(sp.exp(-8 / sigma**2) / sigma**7, sigma)
    assert _sigma_right_limit(1 / sigma**7, sigma) is None


@pytest.mark.parametrize(
    ("data", "candidate"),
    [
        (["1", "3"], {"posterior:alpha": "7/2", "posterior:beta": "8"}),
        (["20", "30"], {"posterior:alpha": "3", "posterior:beta": "600"}),
    ],
)
def test_wrong_normal_scale_posterior_is_withheld(engine, data, candidate) -> None:
    result = posterior(
        engine,
        "normal",
        ["sigma"],
        {
            "family": "inverse_gamma",
            "parametrization": "sqrt",
            "parameters": {"alpha": "2", "beta": "3"},
        },
        {"mu": "0"},
        data=data,
        iid=True,
        # Missing Jacobian, or a wrong scale when the generic probes lie in the tail.
        candidate=candidate,
    )
    assert (result.status, result.reason) == (Status.NOT_VERIFIED, "verification_failed")
    assert result.posterior is None


@pytest.mark.parametrize(
    ("prior", "message"),
    [
        (None, "give the prior"),
        (
            {
                "family": "inverse_gamma",
                "parametrization": "sqrt",
                "parameters": {"alpha": "2", "beta": "3"},
            },
            "requires estimating Normal sigma",
        ),
    ],
)
def test_normal_variance_refuses_missing_prior_or_scale_transform(engine, prior, message) -> None:
    result = posterior(
        engine, "normal", ["v"], prior, {"mu": "0"}, parametrization="variance", data=["1"]
    )
    assert (result.status, result.reason) == (Status.PARSE_ERROR, "parse_error")
    assert result.posterior is None and message in result.message


def test_normal_mean_uses_supplied_observations(engine) -> None:
    result = posterior(
        engine,
        "normal",
        ["mu"],
        {"family": "normal", "parametrization": "variance", "parameters": {"mu": "0", "v": "1"}},
        {"v": "4"},
        parametrization="variance",
        data=["1", "3"],
        iid=True,
    )
    assert result.status is Status.OK and result.posterior is not None
    assert result.posterior.parameters == {"mu": "2/3", "v": "2/3"}


@pytest.mark.parametrize(
    ("family", "estimate", "parameters", "prior", "data", "right", "wrong", "parametrization"),
    [
        (
            "normal",
            ["mu"],
            {"v": "2/5"},
            {
                "family": "normal",
                "parametrization": "variance",
                "parameters": {"mu": "12", "v": "2/5"},
            },
            ["12"],
            {"mu": "12", "v": "1/5"},
            {"mu": "13", "v": "1/5"},
            "variance",
        ),
        (
            "poisson",
            ["lam"],
            {},
            {"family": "gamma", "parameters": {"alpha": "30", "beta": "1"}},
            ["1000"],
            {"alpha": "1030", "beta": "2"},
            {"alpha": "1030", "beta": "3"},
            None,
        ),
        (
            "binomial",
            ["p"],
            {"n": "500"},
            {"family": "beta", "parameters": {"alpha": "2", "beta": "2"}},
            ["500"],
            {"alpha": "502", "beta": "2"},
            {"alpha": "502", "beta": "3"},
            None,
        ),
    ],
)
def test_posterior_comparison_checks_concentrated_densities(
    engine, family, estimate, parameters, prior, data, right, wrong, parametrization
) -> None:
    args = dict(parametrization=parametrization, data=data)
    control = posterior(
        engine,
        family,
        estimate,
        prior,
        parameters,
        **args,
        candidate={f"posterior:{k}": v for k, v in right.items()},
    )
    assert control.status is Status.OK and control.posterior is not None, control
    result = posterior(
        engine,
        family,
        estimate,
        prior,
        parameters,
        **args,
        candidate={f"posterior:{k}": v for k, v in wrong.items()},
    )
    assert result.status is Status.NOT_VERIFIED and result.posterior is None, result


def test_a_conjugate_family_is_found_not_looked_up(engine) -> None:
    r = posterior(
        engine,
        "poisson",
        ["lam"],
        {"family": "gamma", "parameters": {"alpha": "alpha", "beta": "beta"}},
        observation="x",
        sample_size="n",
        iid=True,
    )
    assert r.status is Status.OK and r.posterior is not None and r.posterior.family == "gamma"
    assert r.posterior.parameters["beta"] == "beta + n" and r.evidence == "conditional"
    # a beta prior on a Poisson rate gives a kernel outside the supported families
    bad = posterior(
        engine,
        "poisson",
        ["lam"],
        {"family": "beta", "parameters": {"alpha": "alpha", "beta": "beta"}},
        observation="x",
        sample_size="n",
        iid=True,
    )
    assert (bad.status, bad.reason) == (
        Status.UNSUPPORTED,
        "kernel_not_recognised",
    ) and bad.posterior is None


@pytest.mark.parametrize(
    "wrong",
    [
        {"posterior:alpha": "alpha + k", "posterior:beta": "beta"},  # not updated
        {
            "posterior:alpha": "alpha + k",
            "posterior:beta": "beta + n",
        },  # counts the successes twice
        {"posterior:alpha": "alpha", "posterior:beta": "beta + n - k"},
        {"posterior:alpha": "alpha + k", "posterior:beta": "beta + n - k + 1/1000000"},
    ],
)
def test_wrong_posteriors_are_rejected(engine, wrong) -> None:
    r = posterior(
        engine,
        "binomial",
        ["p"],
        {"family": "beta", "parameters": {"alpha": "alpha", "beta": "beta"}},
        {"n": "n"},
        observation="k",
        candidate=wrong,
    )
    assert r.status is Status.NOT_VERIFIED and r.posterior is None


def test_an_invalid_prior_is_refused(engine) -> None:
    r = posterior(
        engine,
        "binomial",
        ["p"],
        {"family": "beta", "parameters": {"alpha": "-1", "beta": "beta"}},
        {"n": "n"},
        observation="k",
    )
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "parameter_invalid")


# ---------------------------------------------------------------- unestablished constraints (#233)


def _moments(engine, family, parameters, assumptions=None, **kw):
    return engine.statistical_model(
        StatModelInput(
            family=family,
            parameters=parameters,
            action="moments",
            assumptions=assumptions or {},
            **kw,
        )
    )


def test_an_unestablished_constraint_of_a_given_parameter_is_a_premise(engine) -> None:
    kw = {"parametrization": "variance"}
    open_ = _moments(engine, "normal", {"mu": "0", "v": "v"}, **kw)
    assert open_.status is Status.OK and open_.evidence == "conditional"
    assert any("v > 0" in p for p in open_.premises)
    assert all(s.evidence == "conditional" for s in open_.steps)
    declared = _moments(engine, "normal", {"mu": "0", "v": "v"}, {"v": ["positive"]}, **kw)
    assert declared.evidence == "identity" and not declared.premises
    bad = _moments(engine, "normal", {"mu": "0", "v": "-1"}, **kw)
    assert bad.status is Status.CONDITIONS_NOT_SATISFIED and bad.reason == "parameter_invalid"


def test_a_symbolic_bernoulli_p_is_conditional_and_a_number_is_not(engine) -> None:
    assert _moments(engine, "bernoulli", {"p": "p"}).evidence == "conditional"
    assert _moments(engine, "bernoulli", {"p": "1/3"}).evidence == "identity"


def test_the_constraint_of_an_estimated_parameter_is_not_a_premise(engine) -> None:
    result = mle(
        engine, "bernoulli", ["p"], assumptions={"n": ["integer", "positive"], "x": ["real"]}
    )
    assert not any("parameter space" in p for p in result.premises)
    assert {c.role for c in result.conditions if c.parameter == "p"} == {"estimated"}


def _undeclared_prior(engine, **kw):
    """A Bernoulli posterior whose Beta hyperparameters are undeclared symbols (used to crash)."""
    return engine.statistical_model(
        StatModelInput(
            family="bernoulli",
            estimate=["p"],
            observation="x",
            action="posterior",
            prior={"family": "beta", "parameters": {"alpha": "a", "beta": "b"}},
            # declared like the family's observation, so a candidate's x is the same symbol
            assumptions={"x": ["integer", "nonnegative"]},
            **kw,
        )
    )


def test_an_undeclared_prior_hyperparameter_is_a_premise(engine) -> None:
    r = _undeclared_prior(engine)
    assert r.status is Status.OK and r.evidence == "conditional"
    assert any("a > 0" in p for p in r.premises) and any("b > 0" in p for p in r.premises)
    assert all(s.evidence == "conditional" for s in r.steps)
    assert all(c.passed for c in r.checks)
    hyper = {c.parameter: c for c in r.conditions if (c.parameter or "").startswith("prior:")}
    assert set(hyper) == {"prior:alpha", "prior:beta"}
    assert not any(c.established for c in hyper.values())


@pytest.mark.parametrize(
    "wrong",
    [
        {"posterior:alpha": "a", "posterior:beta": "b"},  # not updated
        {"posterior:alpha": "a + x", "posterior:beta": "b + x"},  # wrong failure count
        {"posterior:alpha": "a + x", "posterior:beta": "b - x + 1 + 1/1000000"},
    ],
)
def test_wrong_posteriors_with_undeclared_hyperparameters_are_rejected(engine, wrong) -> None:
    r = _undeclared_prior(engine, candidate=wrong)
    assert r.status is Status.NOT_VERIFIED and r.posterior is None


def test_the_right_posterior_with_undeclared_hyperparameters_is_accepted(engine) -> None:
    r = _undeclared_prior(
        engine, candidate={"posterior:alpha": "a + x", "posterior:beta": "b - x + 1"}
    )
    assert r.status is Status.OK and r.evidence == "conditional"


def test_a_normal_prior_is_read_by_the_names_of_its_parameters(engine) -> None:
    """QA 2026-12-22: {"mu", "v"} was refused with "the prior has the parameters mu, sigma"."""

    def run(prior):
        return engine.statistical_model(
            StatModelInput(
                family="normal",
                parametrization="variance",
                parameters={"v": "9/25"},
                estimate=["mu"],
                prior=prior,
                action="posterior",
                iid=True,
                sample_size="n",
                assumptions={"n": ["integer", "positive"]},
            )
        )

    by_variance = run({"family": "normal", "parameters": {"mu": "9/2", "v": "2/5"}})
    assert by_variance.status is Status.OK, by_variance.message
    v = parse_text(by_variance.posterior.parameters["v"], {"n": ["integer", "positive"]})
    n = next(iter(v.free_symbols))
    assert sp.simplify(v - 1 / (sp.Rational(5, 2) + 25 * n / 9)) == 0
    assert v.subs(n, 100) == sp.Rational(18, 5045)  # and not 9/1009, a variance misread from the sd
    # A set of names that is no parametrisation of the family stays refused.
    assert (
        run({"family": "normal", "parameters": {"mu": "9/2", "w": "2/5"}}).status
        is Status.PARSE_ERROR
    )
    assert run({"family": "normal", "parameters": {"mu": "9/2"}}).reason == "parameter_missing"
