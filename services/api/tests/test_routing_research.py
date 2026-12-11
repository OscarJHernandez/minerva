"""Research lookups use authoritative cards; fully specified joint models retain their parameters."""

import asyncio

import pytest
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
from minerva_api.agent.prompts import GROUP_RULES
from minerva_api.agent.replay import ReplayLLM, say
from minerva_api.agent.routing import RouteContext, plan_route
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_knowledge import KnowledgeBase

MODEL = (
    "x=[2, 4, 8]; iid N(mu,v); v ~ inverse-gamma(shape=4,scale=3); "
    "mu|v ~ N(-1,v/5); derive the joint posterior and marginal densities for mu and sigma=sqrt(v)."
)


def test_unknown_multivariate_normal_prior_handoff_is_explicit_and_conservative() -> None:
    rules = " ".join(GROUP_RULES["statistics"])
    assert "prob.normal_inverse_wishart_joint_posterior" in rules
    assert "prob.flat_mean_jeffreys_covariance_joint_posterior" in rules
    assert "prob.two_pair_unknown_means_correlation" in rules


def test_unspecified_multivariate_normal_prior_does_not_route_to_a_guessed_prior() -> None:
    question = (
        "For iid multivariate Normal observations with both the mean vector and covariance unknown, "
        "derive the joint posterior."
    )
    assert plan_route(question) is None


def test_an_explicit_unmatched_prior_is_not_routed_to_a_nearby_handbook_prior() -> None:
    question = (
        "For iid vectors from a multivariate Normal with both mean and covariance unknown, "
        "derive the joint posterior under an independent inverse-Wishart prior on Sigma and a "
        "point-mass prior on mu."
    )
    assert plan_route(question) is None


def test_closed_joint_model_reads_only_the_supplied_values() -> None:
    route = plan_route(MODEL)
    assert route is not None
    assert route.arguments["prior"] == {
        "family": "normal_inverse_gamma",
        "parameters": {"m0": "-1", "kappa0": "5", "alpha": "4", "beta": "3"},
    }
    assert route.arguments["data"] == ["2", "4", "8"] and route.arguments["iid"] is True


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("iid", "correlated"),
        ("iid", "not iid"),
        ("scale=3", "rate=3"),
        ("v/5", "5*v"),
        ("sqrt(v)", "v"),
        ("x=[2, 4, 8]", "x=[2, y, 8]"),
        ("joint posterior", "joint posterior under truncation"),
        ("iid", "both draws are independent from"),
    ],
)
def test_unreadable_or_conflicting_premises_do_not_route(old, new):
    assert plan_route(MODEL.replace(old, new)) is None


@pytest.mark.parametrize(
    ("question", "tool", "reason"),
    [
        (MODEL, "statistical_model", "joint_normal_posterior"),
        ("Prove the Gauss-Markov theorem.", "get_entry", "hypothesis_derivation"),
        ("Derive Welch's t-test from first principles.", "get_entry", "hypothesis_derivation"),
    ],
)
def test_real_loop_keeps_the_routed_research_card(question, tool, reason):
    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load())

    async def simulate():
        return [
            event
            async for event in run_agent(
                ReplayLLM([say("The result is in the card.")]),
                [{"role": "user", "content": question}],
                ctx,
                AgentLimits(max_seconds=20),
                info=TurnInfo(routing=True),
            )
        ]

    events = asyncio.run(simulate())
    msg = next(e["data"] for e in events if e["event"] == "message")
    step = msg["trace"][0]
    assert step["routed"] and step["name"] == tool and step["status"] == "ok"
    assert msg["debug"]["routing"]["reason"] == reason


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Derive Wilks' theorem from first principles.", "test.likelihood_ratio"),
        ("Derive Gauss\u2013Markov.", "prob.gauss_markov_blue"),
        ("Assume a fixed full-rank design. Show that OLS is BLUE.", "prob.gauss_markov_blue"),
        ("Is OLS BLUE under heteroskedasticity?", None),
        ("Show that OLS is BLUE under arbitrary heteroskedasticity.", None),
        ("Prove that OLS is biased.", None),
        ("Compare Wilks' theorem and Gauss-Markov.", None),
        ("Which test is appropriate for these data?", None),
    ],
)
def test_statistical_theorem_reference_requires_a_proof_request(question, expected):
    route = plan_route(question)
    assert (route.arguments["id"] if route else None) == expected


def test_theorem_audit_reopens_only_an_unambiguous_previous_reference():
    audit = "Please audit the two central equations in your previous answer."
    wilks = ("get_entry", {"id": "test.likelihood_ratio"})
    blue = ("get_entry", {"id": "prob.gauss_markov_blue"})
    route = plan_route(audit, RouteContext(previous_calls=(("search_handbook", {}), wilks)))
    assert route is not None and route.arguments == wilks[1]
    for history in [
        (wilks, blue),
        (wilks, ("simplify", {"latex": "x"})),
        (("search_handbook", {}),),
    ]:
        assert plan_route(audit, RouteContext(previous_calls=history)) is None
    assert plan_route("Compute a p-value.", RouteContext(previous_calls=(wilks,))) is None
