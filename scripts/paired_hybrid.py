"""Paired local registry experiment. Store raw observations privately for answer review."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.evaluation.cli import _context
from minerva_api.agent.evaluation.hybrid import HybridPlan
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.evaluation.score import score_case
from minerva_api.agent.llm import OllamaClient
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.params import EffectiveParams
from minerva_api.agent.toolsets import group_of, groups_in_text

PARAMS = EffectiveParams(
    num_ctx=32768,
    num_predict=1024,
    temperature=0,
    top_p=None,
    top_k=None,
    think=False,
    history_messages=20,
    history_tokens=None,
    toolset="auto",
)


async def run(args):
    deployed = args.model == "qwen4:35b-a3b"
    params = (
        PARAMS.model_copy(
            update={"num_ctx": 49152, "num_predict": 12288, "temperature": 0.2, "think": True}
        )
        if deployed
        else PARAMS
    )
    ctx = _context(10 if deployed else 30)
    url = os.environ.get("MINERVA_EVAL_BASE_URL", "http://127.0.0.1:11434")
    cases = load_suite(args.suite)
    plan = HybridPlan.load(args.hybrid_tools, (c.prompt for c in cases))

    def changes(c):
        active = groups_in_text(c.prompt)
        return plan.augment(active, c.prompt) != active

    cases.sort(key=lambda c: (not changes(c), groups_in_text(c.prompt)))
    # Raw turns can contain private text. Refuse overwrites and restrict access at creation.
    with os.fdopen(os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
        for i, c in enumerate(cases):
            if not changes(c) and args.changed_only:
                continue
            if args.unchanged_only and changes(c):
                continue
            if args.core_only and group_of(c.expected_tool):
                continue
            for seed in args.seeds:
                client = OllamaClient(
                    url,
                    args.model,
                    temperature=params.temperature,
                    timeout_seconds=180,
                    seed=seed,
                    think=params.think,
                    strip_thinking=not deployed,
                    options=params.ollama_options(),
                )
                arms = [False, True] if changes(c) else [False]
                if (i + seed) % 2:
                    arms.reverse()
                for enabled in arms:
                    obs = await observe(
                        client,
                        c,
                        ctx,
                        AgentLimits(max_seconds=180 if deployed else 150),
                        params=params,
                        routing=True,
                        hybrid=plan if enabled else None,
                    )
                    result = score_case(c, obs)
                    print(
                        json.dumps(
                            dict(
                                case=c.id,
                                seed=seed,
                                params=params.model_dump(),
                                model=args.model,
                                hybrid=enabled,
                                changed=changes(c),
                                plan=plan.fingerprint,
                                result=result.model_dump(mode="json"),
                                observation=vars(obs),
                            )
                        ),
                        file=f,
                        flush=True,
                    )
                    print(c.id, seed, enabled, result.passed, result.seconds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen4:35b-a3b")
    parser.add_argument("--suite", choices=["registry", "hybrid_probes"], default="registry")
    parser.add_argument("--hybrid-tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--changed-only", action="store_true")
    subset.add_argument("--unchanged-only", action="store_true")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[299])
    asyncio.run(run(parser.parse_args()))
