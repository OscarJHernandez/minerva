"""Exercise dirac_algebra through the same validated agent-tool entry point as chat."""

import asyncio
import re

import pytest
from minerva_api.agent.llm import Chunk, ToolCall, Usage
from minerva_api.agent.loop import AgentLimits, run_agent
from minerva_api.agent.mathinput import ASK_USER_INSTRUCTION, RETRY_INSTRUCTION
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

CONV = {"signature": "+---", "clifford": "+"}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_group_is_discoverable_and_outside_the_core() -> None:
    assert GROUP_TOOLS["qft"] == ("dirac_algebra", "nuclear_forces")
    for text in (
        "trace of four gamma matrices",
        "the Dirac trace tr(gamma5 ...)",
        "spin-averaged |M|^2 for Compton scattering",
        "Passarino-Veltman reduction of a bubble",
        "the QED vertex correction and the anomalous magnetic moment",
        "a scalar triangle integral C0",
    ):
        assert re.search(GROUP_KEYWORDS["qft"], text, re.IGNORECASE), text
    assert not re.search(GROUP_KEYWORDS["qft"], "roll two dice", re.IGNORECASE)
    required = TOOLS["dirac_algebra"].schema()["function"]["parameters"]["required"]
    assert required == ["action"]


def test_trace_is_numerical_evidence_not_proof(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "trace",
            **CONV,
            "dimension": "4",
            "momenta": ["p", "q"],
            "expression": "\\slashed{p}\\slashed{q}",
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "numeric"


def test_missing_convention_is_a_typed_refusal(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "trace",
            "dimension": "4",
            "momenta": ["p", "q"],
            "expression": "\\slashed{p}\\slashed{q}",
        },
        ctx,
    )
    assert out.status != "ok"
    assert out.evidence is None or not out.evidence.accepted
    # QA 2026-12-16: the model retried three times instead of asking; the result now says to ask
    assert out.for_model.endswith(ASK_USER_INSTRUCTION)
    assert RETRY_INSTRUCTION not in out.for_model


def test_gamma5_in_d_dimensions_is_refused_without_a_default(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "trace",
            **CONV,
            "epsilon_convention": "-1",
            "dimension": "d",
            "momenta": ["a", "b", "c", "e"],
            "expression": "\\gamma_5 \\slashed{a}\\slashed{b}\\slashed{c}\\slashed{e}",
        },
        ctx,
    )
    assert out.status != "ok"
    assert "gamma5" in out.for_model.lower() or "scheme" in out.for_model.lower()


def test_tree_level_needs_a_declared_spin_average(ctx: ToolContext) -> None:
    args = {
        "action": "amplitude_squared",
        **CONV,
        "process": "ee_to_mumu",
        "electron_mass": "0",
        "muon_mass": "0",
    }
    assert execute("dirac_algebra", args, ctx).status != "ok"
    out = execute("dirac_algebra", {**args, "spin_average": "initial_states"}, ctx)
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted


def test_qed_vertex_through_the_tool(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "qed_vertex",
            **CONV,
            "loop_dimension": "4-2eps",
            "scalars": ["m"],
            "masses": ["m"],
            "invariants": ["0"],
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "numeric"
    assert "F_2(0) = \\frac{1}{2 \\pi}" in out.for_model


def test_three_point_above_threshold_is_refused(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "three_point",
            **CONV,
            "loop_dimension": "4-2eps",
            "masses": ["1", "1", "1"],
            "invariants": ["5", "0", "0"],
        },
        ctx,
    )
    assert out.status == "unsupported"
    assert out.evidence is None or not out.evidence.accepted


def test_n2_sequence_corrections_are_progress_not_a_stuck_loop(ctx: ToolContext) -> None:
    """Each fixable refusal is recoverable with its own (code, symbols): the failure budget sees progress."""
    from minerva_api.agent.recovery import failure_signature

    base = {
        "action": "passarino_veltman",
        "signature": "+---",
        "clifford": "+",
        "masses": ["m", "m"],
    }
    first = execute("dirac_algebra", {**base, "invariants": ["0"]}, ctx)
    second = execute("dirac_algebra", {**base, "momentum_squared": "2"}, ctx)
    third = execute("dirac_algebra", {**base, "momentum_squared": "2", "scalars": ["m"]}, ctx)
    sig1, sig2 = failure_signature(first), failure_signature(second)
    assert sig1 == ("missing_argument", ("momentum_squared",))
    assert sig2 == ("undeclared_symbol", ("m",))
    assert third.status == "ok"


def test_dimension_with_the_loop_regulator_names_the_right_field(ctx: ToolContext) -> None:
    out = execute(
        "dirac_algebra",
        {
            "action": "trace",
            "dimension": "4-2eps",
            **CONV,
            "momenta": ["p"],
            "expression": "\\slashed{p}",
        },
        ctx,
    )
    assert out.status != "ok" and "loop_dimension" in out.for_model


def test_equivalent_bilinear_and_two_loop_through_the_tool(ctx: ToolContext) -> None:
    eq = execute(
        "dirac_algebra",
        {
            "action": "equivalent",
            **CONV,
            "dimension": "4",
            "expression": r"\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma\gamma_\mu",
            "other": r"-2\gamma^\sigma\gamma^\rho\gamma^\nu",
        },
        ctx,
    )
    assert eq.status == "ok" and eq.evidence is not None and eq.evidence.accepted
    bad = execute(
        "dirac_algebra",
        {
            "action": "bilinear",
            **CONV,
            "momenta": ["p_f", "p_i"],
            "scalars": ["m"],
            "electron_mass": "m",
            "definitions": ["q = p_f - p_i", "P = p_f + p_i"],
            "expression": r"\bar{u}(p_f)\gamma^\mu u(p_i)",
            "other": r"\bar{u}(p_f)\left[\frac{P^\mu}{2m} - i\sigma^{\mu\nu}\frac{q_\nu}{2m}\right]u(p_i)",
        },
        ctx,
    )
    assert "fails" in bad.for_model
    tl = execute(
        "dirac_algebra",
        {
            "action": "two_loop",
            "signature": "+---",
            "loop_dimension": "4-2eps",
            "two_loop_kind": "sunset",
            "momentum_squared": "-3",
        },
        ctx,
    )
    assert tl.status == "ok"
    # QA 2026-12-16: a passed result is the reply's evidence; a failed identity or an inequality is not
    assert any(k.startswith("I = ") for k in tl.known_latex)
    assert eq.known_latex == [
        r"\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma\gamma_\mu = -2\gamma^\sigma\gamma^\rho\gamma^\nu"
    ]
    assert bad.known_latex == []
    good = execute(
        "dirac_algebra",
        {
            "action": "bilinear",
            **CONV,
            "momenta": ["p_f", "p_i"],
            "scalars": ["m"],
            "electron_mass": "m",
            "definitions": ["q = p_f - p_i", "P = p_f + p_i"],
            "expression": r"\bar{u}(p_f)\gamma^\mu u(p_i)",
            "other": r"\bar{u}(p_f)\left[\frac{P^\mu}{2m} + i\sigma^{\mu\nu}\frac{q_\nu}{2m}\right]u(p_i)",
        },
        ctx,
    )
    assert good.status == "ok" and len(good.known_latex) == 1 and "=" in good.known_latex[0]


def test_gordon_decomposition_is_known_latex_and_no_fit_lists_nothing(ctx: ToolContext) -> None:
    base = {
        "action": "bilinear_decompose",
        **CONV,
        "momenta": ["p_f", "p_i"],
        "electron_mass": "m",
        "definitions": ["q = p_f - p_i", "P = p_f + p_i"],
        "expression": r"\bar{u}(p_f)\gamma^\mu u(p_i)",
    }
    structures = [
        r"\bar{u}(p_f)\frac{P^\mu}{2m}u(p_i)",
        r"\bar{u}(p_f)\frac{i\sigma^{\mu\nu}q_\nu}{2m}u(p_i)",
    ]
    good = execute("dirac_algebra", {**base, "structures": structures}, ctx)
    assert good.status == "ok" and len(good.known_latex) == 1
    assert good.known_latex[0].startswith(base["expression"] + " = ")
    bad = execute("dirac_algebra", {**base, "structures": structures[:1]}, ctx)
    assert bad.status != "ok" and bad.known_latex == []


COUNTERTERM = {
    "action": "counterterm",
    "signature": "+---",
    "interaction": r"-\frac{\lambda}{4!}\phi^4",
    "loop_dimension": "4-2eps",
    "masses": ["m"],
    "scalars": ["lambda", "m"],
    "scheme": "MSbar",
}


def _reply_status(ctx: ToolContext, reply: str) -> dict[str, str]:
    """Run one chat turn: the model calls the counterterm action, then writes `reply`. The status of each
    formula of the reply, by its text."""

    class Model:
        name = "scripted"
        provider = "test"

        async def chat(self, messages, tools):  # type: ignore[no-untyped-def]
            if messages[-1]["role"] == "user":
                yield Chunk(tool_calls=[ToolCall("dirac_algebra", COUNTERTERM)])
            else:
                yield Chunk(text=reply)
            yield Chunk(usage=Usage(finish_reason="stop"))

    async def go():  # type: ignore[no-untyped-def]
        history = [{"role": "user", "content": "One-loop MS-bar mass counterterm of lambda phi^4?"}]
        limits = AgentLimits(max_seconds=120, max_thinking_seconds=None)
        return [e async for e in run_agent(Model(), history, ctx, limits)]

    final = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    return {
        s["value"]: s["status"]
        for b in final["blocks"]
        if b["kind"] == "text"
        for s in b["segments"]
        if s["type"] != "text"
    }


def test_a_restated_msbar_counterterm_is_linked_to_the_tool(ctx: ToolContext) -> None:
    """QA re-test: the row printed `\\ln 4\\pi`, which the claim parser refuses as an ambiguous argument of
    `\\ln`, and counterterm rows were not evidence: a correct restatement stayed "not checked"."""
    out = execute("dirac_algebra", COUNTERTERM, ctx)
    assert out.status == "ok"
    assert all(r"\ln 4\pi" not in f for f in out.known_latex)
    assert any(f.startswith(r"\delta m^2 = ") and r"\ln(4\pi)" in f for f in out.known_latex)
    right = r"\delta m^2 = \frac{\lambda m^2}{32\pi^2}\left(\frac{1}{\epsilon} - \gamma_E + \ln(4\pi)\right)"
    wrong = r"\delta m^2 = \frac{\lambda m^2}{16\pi^2}\left(\frac{1}{\epsilon} - \gamma_E + \ln(4\pi)\right)"
    statuses = _reply_status(ctx, f"The mass counterterm is $${right}$$")
    assert statuses[right] == "from_tool", statuses
    # wrong twin: twice the coefficient is not linked
    statuses = _reply_status(ctx, f"The mass counterterm is $${wrong}$$")
    assert statuses[wrong] != "from_tool", statuses


def test_a_refused_counterterm_lists_nothing(ctx: ToolContext) -> None:
    out = execute("dirac_algebra", {**COUNTERTERM, "scheme": None}, ctx)
    assert out.status != "ok" and out.known_latex == []


def test_bilinear_missing_mass_can_retry_from_user_input(ctx: ToolContext) -> None:
    args = {
        "action": "bilinear",
        **CONV,
        "momenta": ["p_i", "p_f"],
        "expression": r"\bar{u}(p_f)\gamma^\mu u(p_i)",
        "other": r"\bar{u}(p_f)\gamma^\mu u(p_i)",
    }
    missing = execute("dirac_algebra", args, ctx)
    assert missing.status == "parse_error"
    assert '"code":"missing_argument"' in missing.for_model
    assert '"field":"electron_mass"' in missing.for_model
    assert '"recoverable":true' in missing.for_model
    assert '{"electron_mass":"m"}' in missing.for_model
    assert missing.for_model.endswith(RETRY_INSTRUCTION)
    fixed = execute("dirac_algebra", args | {"electron_mass": "m"}, ctx)
    assert fixed.status == "ok", fixed.for_model
