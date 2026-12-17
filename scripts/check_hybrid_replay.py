"""Audit actual model inputs and execute reference calls in both conditions for each prompt."""

import argparse
import asyncio
import json
from pathlib import Path

from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.evaluation.cli import _context
from minerva_api.agent.evaluation.hybrid import HybridPlan
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.evaluation.score import score_case
from minerva_api.agent.llm import ollama_messages
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.toolsets import groups_in_text
from paired_hybrid import PARAMS


async def check(suite, path):
    ctx = _context()
    params = PARAMS.model_copy(
        update={"num_ctx": 49152, "num_predict": 12288, "temperature": 0.2, "think": True}
    )
    cases = load_suite(suite)
    plan = HybridPlan.load(path, (c.prompt for c in cases))
    results = {}
    for c in cases:
        active = groups_in_text(c.prompt)
        change = plan.augment(active, c.prompt) != active
        entry = {"changed": change}
        requests = []
        evidence = []
        for arm, selector in (("auto", None), ("hybrid", plan)):
            # Use the routed chat context to check which model requests actually differ.
            probe = ReplayLLM([say("Please clarify.")])
            initial = await observe(
                probe,
                c,
                ctx,
                AgentLimits(max_seconds=150),
                params=params,
                routing=True,
                hybrid=selector,
            )
            if initial.error or not probe.seen:
                raise RuntimeError(f"missing model request for {c.id}")
            requests.append((ollama_messages(probe.seen[0]), probe.tools_seen[0]))
            # Disable pre-routing for the separate reference replay so the requested tool
            # is run once regardless of the model's pre-existing deterministic routes.
            ref = c.reference
            llm = ReplayLLM([call(ref.tool, ref.arguments), say("See the result card.")])
            obs = await observe(
                llm,
                c,
                ctx,
                AgentLimits(max_seconds=150),
                params=params,
                routing=False,
                hybrid=selector,
            )
            r = score_case(c, obs)
            flags = r.turn_checks[0]
            entry[arm] = {
                "offered": flags.offered,
                "arguments": flags.arguments,
                "card": flags.card,
            }
            evidence.append(
                [
                    (
                        s.get("status"),
                        s.get("verified_latex"),
                        s.get("quoted"),
                        s.get("restrictions"),
                    )
                    for s in obs.trace
                ]
            )
            if not (flags.arguments and flags.card and r.tool_selected and not obs.error):
                print("reference mismatch", c.id, arm, r.notes, flush=True)
        entry["equal_evidence"] = evidence[0] == evidence[1]
        entry["equal_requests"] = requests[0] == requests[1]
        if not change and not entry["equal_requests"]:
            raise RuntimeError(f"unexpected difference for {c.id}")
        results[c.id] = entry
        print(c.id, entry, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["registry", "hybrid_probes"], required=True)
    parser.add_argument("--hybrid-tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(asyncio.run(check(args.suite, args.hybrid_tools)), indent=2) + "\n"
    )
