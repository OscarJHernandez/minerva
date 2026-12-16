"""Cross-domain replay: discovery may add schemas but cannot edit arguments or evidence."""

import asyncio

import pytest
from minerva_api.agent.evaluation.cases import ArgCheck, EvalCase, ExpectCard
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.evaluation.score import score_case
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.params import EffectiveParams
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

PARAMS = EffectiveParams(
    num_ctx=65536,
    num_predict=None,
    temperature=0,
    top_p=None,
    top_k=None,
    think=False,
    history_messages=20,
    history_tokens=None,
    toolset="auto",
)


@pytest.fixture(scope="module")
def ctx():
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


@pytest.mark.parametrize(
    ("tool", "prompt", "args"),
    [
        ("group_theory", "Describe S3 and its subgroups.", {"action": "describe", "group": "S3"}),
        (
            "neural_network",
            "Backpropagation for one identity layer of weight 2, bias 0, x=3 and y=1. Use half sum MSE.",
            {
                "action": "forward_backward",
                "layers": [{"weights": [["2"]], "biases": ["0"], "activation": "identity"}],
                "x": ["3"],
                "y": ["1"],
                "loss": "mse",
                "mse_scale": "half_sum",
            },
        ),
        (
            "logistic_regression",
            "Derive the logistic regression score for independent observations y=(1,0) with rows (1),(2) and coefficient b.",
            {
                "design": [["1"], ["2"]],
                "outcomes": [1, 0],
                "coefficients": ["b"],
                "independent_observations": True,
            },
        ),
        (
            "electromagnetism",
            "ampere SI: isolated infinite steady vacuum wire along +z, I=4 A, r=2 m, cw",
            {"action": "integral_law"},
        ),
    ],
)
def test_retrieval_cannot_change_computation(ctx, tool, prompt, args):
    case = EvalCase(
        id="paired",
        category="symbolic",
        prompt=prompt,
        expected_tool=tool,
        args=ArgCheck(equals=args),
        expect_card=ExpectCard(),
        source="Explicit small examples",
    )
    offered = []
    evidence = []
    for semantic in [False, True]:
        llm = ReplayLLM([call(tool, args), say("See the conditions and results on the card.")])
        obs = asyncio.run(
            observe(
                llm, case, ctx, AgentLimits(max_seconds=90), params=PARAMS, semantic_tools=semantic
            )
        )
        result = score_case(case, obs)
        assert result.passed, (result.notes, obs.error, obs.trace)
        assert obs.calls == [(tool, args)]
        offered.append([t["function"]["name"] for t in llm.tools_seen[0]])
        assert result.turn_checks[0].offered == (tool in offered[-1])
        step = obs.trace[0]
        evidence.append(
            (
                step["status"],
                step.get("verified_latex"),
                step.get("quoted"),
                step.get("restrictions"),
            )
        )
        card = obs.cards[obs.call_ids[0]]
        if tool == "group_theory":
            assert card["data"]["describe"]["subgroup_total"] == 6
        if tool == "electromagnetism":
            assert card["data"]["result"]["evidence"] == "conditional" and not step.get(
                "verified_latex"
            )
    assert offered[0] == offered[1][: len(offered[0])]
    assert evidence[0] == evidence[1]


def registry_cases():
    from minerva_api.agent.evaluation.cases import load_suite

    return load_suite("registry")


@pytest.mark.parametrize("case", registry_cases(), ids=lambda c: c.expected_tool)
def test_registry_call_survives_the_agent_loop(ctx, case):
    reference = case.reference
    llm = ReplayLLM([call(reference.tool, reference.arguments), say("See the result card.")])
    obs = asyncio.run(
        observe(llm, case, ctx, AgentLimits(max_seconds=90), params=PARAMS, semantic_tools=True)
    )
    result = score_case(case, obs)
    assert result.tool_selected and result.tool_reached, (obs.error, result.notes)
    checks = result.turn_checks[0]
    assert checks.offered == any(t["function"]["name"] == reference.tool for t in llm.tools_seen[0])
    assert checks.arguments and checks.card, (result.notes, obs.trace)


def test_scope_note_cannot_obscure_the_current_oriented_request(ctx):
    case = EvalCase(
        id="scope-wire",
        category="physics",
        history=[
            {"role": "user", "content": "Target: signed magnetic field"},
            {"role": "assistant", "content": "Please specify the wire and orientation."},
        ],
        prompt="ampere SI: isolated infinite steady vacuum wire along +z, I=4 A, r=2 m, cw",
        expected_tool="electromagnetism",
        source="Oriented SI request with a prior scope label",
    )
    obs = asyncio.run(
        observe(
            ReplayLLM([say("See the conditional field on the card.")]),
            case,
            ctx,
            AgentLimits(max_seconds=90),
            params=PARAMS,
            routing=True,
        )
    )
    assert obs.calls == [("electromagnetism", {"action": "integral_law"})]


def test_hybrid_adds_a_schema_without_calling_the_tool(ctx):
    from minerva_api.agent.evaluation.hybrid import HybridPlan, digest

    c = next(c for c in registry_cases() if c.expected_tool == "evaluate_numeric")
    plan = HybridPlan({digest(c.prompt): "evaluate_numeric"}, "test")
    baseline, hybrid = ReplayLLM([say("Please clarify.")]), ReplayLLM([say("Please clarify.")])
    for llm, selection in ((baseline, None), (hybrid, plan)):
        obs = asyncio.run(observe(llm, c, ctx, AgentLimits(), params=PARAMS, hybrid=selection))
        assert not obs.calls and not obs.error
        assert score_case(c, obs).turn_checks[0].offered == (selection is not None)
    assert baseline.tools_seen[0] == hybrid.tools_seen[0][:-1]
    assert hybrid.tools_seen[0][-1]["function"]["name"] == "evaluate_numeric"
