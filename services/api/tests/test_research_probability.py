"""Synthetic public regressions using independently derived probability results."""

import pytest
import sympy as sp
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx():
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def test_canonical_degenerate_levels(ctx):
    # Three states at zero and two at Delta give a Bernoulli energy indicator.
    out = execute(
        "statistical_mechanics",
        {
            "action": "derive",
            "system": {
                "kind": "levels",
                "levels": [
                    {"energy": "0", "degeneracy": "3"},
                    {"energy": "Delta", "degeneracy": "2"},
                ],
            },
            "assumptions": {"Delta": ["positive"]},
            "quantities": ["Z", "U", "Var_E"],
        },
        ctx,
    )
    assert out.status == "ok" and out.evidence and out.evidence.accepted
    quantities = {q["name"]: q for q in out.card.data["result"]["quantities"]}
    E, beta = sp.symbols("Delta beta", positive=True)
    symbols = {"Delta": E, "beta": beta}
    p = 2 * sp.exp(-beta * E) / (3 + 2 * sp.exp(-beta * E))
    expected = {"Z": 3 + 2 * sp.exp(-beta * E), "U": E * p, "Var_E": E**2 * p * (1 - p)}
    for name, value in expected.items():
        actual = sp.sympify(quantities[name]["text"], locals=symbols)
        assert sp.simplify(actual - value) == 0
        assert sp.simplify(actual + value) != 0
        assert all(check["passed"] for check in quantities[name]["checks"])


def test_ito_cubic_with_nonunit_diffusion(ctx):
    # f'=3x², f''=6x, drift 2 and diffusion 3.
    out = execute(
        "stochastic_process",
        {
            "action": "ito_lemma",
            "calculus": "ito",
            "drift": "2",
            "diffusion": "3",
            "function": "x^3",
        },
        ctx,
    )
    assert out.status == "ok"
    rows = {r["label"]: r["latex"] for r in out.card.data["rows"]}
    assert rows["dt_coefficient"] == r"6 x^{2} + 27 x"
    assert rows["dW_coefficient"] == r"9 x^{2}"
    assert all(c["passed"] for c in out.card.data["checks"])


def test_ito_integral_brownian_isometry(ctx):
    # E[W_s²]=s, so the integral has second moment T²/2 and mean zero.
    out = execute(
        "stochastic_process", {"action": "ito_integral", "function": "x", "horizon": "T"}, ctx
    )
    assert out.status == "ok"
    rows = {r["label"]: r["latex"] for r in out.card.data["rows"]}
    assert rows["closed_form"] == r"- \frac{T}{2} + \frac{W_{T}^{2}}{2}"
    assert rows["conversion_integrand"] == r"\frac{1}{2}"
    assert rows["isometry"] == r"\frac{T^{2}}{2}"


def test_weighted_poisson_coefficient_and_missing_dependence(ctx):
    # X+2Y=3 means (X,Y)=(3,0) or (1,1).
    args = {"terms": [{"rate": "2", "weight": 1}, {"rate": "3", "weight": 2}], "coefficients": [3]}
    out = execute("poisson_counts", {**args, "dependence": "independent"}, ctx)
    assert out.status == "ok"
    result = out.card.data["result"]
    z = sp.Symbol("z")
    pgf = sp.sympify(result["expressions"]["PGF"])
    assert sp.simplify(pgf - sp.exp(2 * z + 3 * z**2 - 5)) == 0
    assert (
        sp.simplify(
            sp.sympify(result["expressions"]["P(total=3)"])
            - sp.exp(-5) * (sp.Rational(8, 6) + 2 * 3)
        )
        == 0
    )
    assert result["evidence"] == "conditional" and not out.known_latex
    refused = execute("poisson_counts", args, ctx)
    assert refused.status == "conditions_not_satisfied"
    assert refused.card.data["result"]["expressions"] == {}


def test_stationary_distribution_asymmetric_chain(ctx):
    # Balance gives pi_a/4 = pi_b/2, hence pi=(2/3,1/3).
    out = execute(
        "markov_chain",
        {
            "action": "stationary",
            "time": "discrete",
            "states": ["a", "b"],
            "matrix": [["3/4", "1/4"], ["1/2", "1/2"]],
        },
        ctx,
    )
    assert out.status == "ok" and out.evidence and out.evidence.check == "symbolic_zero"
    rows = {r["label"]: r["latex"] for r in out.card.data["rows"]}
    assert rows["Stationary distribution"] == r"\pi = \left(\frac{2}{3},\;\frac{1}{3}\right)"
    # The swapped vector fails the first balance equation.
    assert sp.Rational(1, 3) * sp.Rational(1, 4) != sp.Rational(2, 3) * sp.Rational(1, 2)


def test_normal_variance_is_not_standard_deviation(ctx):
    out = execute(
        "statistical_model",
        {
            "family": "normal",
            "parametrization": "variance",
            "parameters": {"mu": "2", "v": "9"},
            "action": "moments",
        },
        ctx,
    )
    assert out.status == "ok"
    moments = out.card.data["result"]["moments"]
    assert moments == {"mean": "2", "variance": "9", "second": "13"}
    assert moments["second"] != "85"
