"""Joint Normal inference and normalized marginal densities."""

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Limits, StatModelInput, Status, parse_text
from minerva_engine.stats import normal_inverse_gamma
from minerva_engine.stats.statmodel import stat_model
from scipy.integrate import quad
from scipy.stats import invgamma, t

CALL = {
    "family": "normal",
    "parametrization": "variance",
    "action": "posterior",
    "estimate": ["mu", "v"],
    "data": ["1.0", "2", "4"],
    "iid": True,
    "prior": {
        "family": "normal_inverse_gamma",
        "parameters": {"m0": "0", "kappa0": "1", "alpha": "2", "beta": "3"},
    },
}


def test_joint_normal_posterior_matches_scipy_marginals() -> None:
    result = Engine().statistical_model(StatModelInput(**CALL))
    assert result.status is Status.OK and result.posterior is not None, result.message
    post = result.posterior
    assert post.family == "normal_inverse_gamma"
    assert post.parameters == {"m": "7/4", "kappa": "4", "alpha": "7/2", "beta": "59/8"}
    assert [(r.parameter, r.family) for r in post.marginals] == [
        ("mu", "student_t"),
        ("v", "inverse_gamma"),
        ("sigma", "sqrt_inverse_gamma"),
    ]
    assert len(result.checks) == 6 and all(c.passed for c in result.checks)
    mean = t(df=7, loc=7 / 4, scale=(59 / 112) ** 0.5)
    variance = invgamma(a=7 / 2, scale=59 / 8)
    for marginal, expected, lower in zip(
        post.marginals,
        (mean.pdf, variance.pdf, lambda x: 2 * x * variance.pdf(x * x)),
        (float("-inf"), 0.0, 0.0),
        strict=True,
    ):
        expression = parse_text(marginal.density_text)
        (variable,) = expression.free_symbols
        actual = sp.lambdify(variable, expression, "math")
        assert quad(actual, lower, float("inf"))[0] == pytest.approx(1.0, rel=1e-10)
        assert [actual(x) for x in (0.5, 1.0, 2.0)] == pytest.approx(
            [expected(x) for x in (0.5, 1.0, 2.0)]
        )


def test_posterior_events_from_emitted_marginal_densities() -> None:
    engine = Engine()
    result = engine.statistical_model(StatModelInput(**CALL))
    assert result.posterior is not None
    marginals = {row.parameter: row.density_text for row in result.posterior.marginals}
    mean = t(df=7, loc=7 / 4, scale=(59 / 112) ** 0.5)
    variance = invgamma(a=7 / 2, scale=59 / 8)
    for parameter, lower, upper, probability in [
        ("mu", 0, 2, mean.cdf(2) - mean.cdf(0)),
        ("sigma", 1, 2, variance.cdf(2**2) - variance.cdf(1**2)),
    ]:
        integral = engine.integrate(
            ExpressionInput(input=marginals[parameter], format="text"),
            parameter,
            str(lower),
            str(upper),
            strategy="numerical",
        )
        assert integral.status is Status.OK and integral.numeric is not None
        assert float(integral.numeric) == pytest.approx(probability, abs=1e-12)


def test_wrong_standard_deviation_density_fails_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    densities = normal_inverse_gamma._densities

    def missing_factor(updated):
        rendered, (mu, v, sigma) = densities(updated)
        return rendered, (mu, v, sigma / 2)

    monkeypatch.setattr(normal_inverse_gamma, "_densities", missing_factor)
    result = stat_model(StatModelInput(**CALL), Limits())
    assert result.status is Status.NOT_VERIFIED and result.posterior is None
    assert any("Jacobian" in c.method and not c.passed for c in result.checks)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"iid": None}, "independence_not_declared"),
        ({"data": None, "sample_size": "n"}, "no_observations"),
        ({"estimate": ["v"], "parameters": {"mu": "0"}}, "parse_error"),
        (
            {
                "prior": {
                    "family": "normal_inverse_gamma",
                    "parameters": {"m0": "0", "kappa0": "0", "alpha": "2", "beta": "3"},
                }
            },
            "parameter_invalid",
        ),
    ],
)
def test_joint_posterior_refuses_missing_or_invalid_inputs(changes, reason) -> None:
    result = Engine().statistical_model(StatModelInput(**{**CALL, **changes}))
    assert result.reason == reason and result.posterior is None
