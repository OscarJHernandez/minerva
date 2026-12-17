"""Interleave two local Minerva revisions, using the same hybrid observations and scorer.

Run against trusted local source trees with the same Python environment. Each revision has a
separate worker process, so imports, prompts and sandbox children belong to the correct tree.
The controller supplies cases and scores both sides. Only private files receive model output.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
from minerva_api.agent.evaluation.cases import EvalCase, cases_digest, load_suite
from minerva_api.agent.evaluation.cli import _context
from minerva_api.agent.evaluation.hybrid import HybridPlan
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.evaluation.score import Observation, score_case
from minerva_api.agent.llm import OllamaClient
from minerva_api.agent.loop import AgentLimits
from paired_hybrid import PARAMS

MODEL = "qwen4:35b-a3b"
SETTINGS = PARAMS.model_copy(
    update={"num_ctx": 49152, "num_predict": 12288, "temperature": 0.2, "think": True}
)
URL = os.environ.get("MINERVA_EVAL_BASE_URL", "http://127.0.0.1:11434")


def requests(original):
    if not original:
        return load_suite("research_transfer")
    source = Path(__file__).resolve().parents[1] / "docs/benchmarks/hybrid-answers-repeat.json"
    previous = json.loads(source.read_text())
    cases = []
    for suite in ("registry", "hybrid_probes"):
        pool = {case.id: case for case in load_suite(suite)}
        cases.extend(pool[row["case"]] for row in previous[suite]["details"])
    # Pin the actual 15 requests even as unrelated tools join the registry.
    if cases_digest(cases) != "d443e6b4adb2":
        raise ValueError("the original comparison cases changed")
    return cases


def schedule(cases, seeds):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("use distinct seeds")
    for i, case in enumerate(cases):
        for j, seed in enumerate(seeds):
            arms = ["before", "after"]
            if (i + j) % 2:
                arms.reverse()
            for arm in arms:
                yield case, seed, arm


def model_digest():
    response = httpx.get(URL.rstrip("/") + "/api/tags", timeout=15, trust_env=False)
    response.raise_for_status()
    return next(m["digest"] for m in response.json()["models"] if m["name"] == MODEL)


async def worker(plan_path):
    ctx = _context(10)
    for line in sys.stdin:
        item = json.loads(line)
        case = EvalCase.model_validate(item["case"])
        plan = HybridPlan.load(plan_path, [case.prompt])
        client = OllamaClient(
            URL,
            MODEL,
            temperature=SETTINGS.temperature,
            timeout_seconds=180,
            seed=item["seed"],
            think=True,
            strip_thinking=False,
            options=SETTINGS.ollama_options(),
        )
        obs = await observe(
            client,
            case,
            ctx,
            AgentLimits(max_seconds=180),
            params=SETTINGS,
            routing=True,
            hybrid=plan,
        )
        print("OBSERVATION " + json.dumps(vars(obs)), flush=True)


def start(root, plan):
    paths = [root / p / "src" for p in ("services/api", "packages/engine", "packages/knowledge")]
    if not all(p.is_dir() for p in paths):
        raise ValueError("missing source directory")
    return subprocess.Popen(  # noqa: S603 - this script in a trusted local checkout
        [sys.executable, str(Path(__file__).resolve()), "--worker", "--plan", str(plan.resolve())],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths))),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def measure(args):
    cases = requests(args.original)
    fingerprint = cases_digest(cases)
    plan = HybridPlan.load(args.plan, (c.prompt for c in cases))
    digest = model_digest()
    workers = {}
    try:
        with os.fdopen(os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            for arm in ("before", "after"):
                workers[arm] = start(getattr(args, arm).resolve(), args.plan)
            for case, seed, arm in schedule(cases, args.seeds):
                proc = workers[arm]
                if model_digest() != digest:
                    raise RuntimeError("model changed")
                print(
                    json.dumps({"case": case.model_dump(mode="json"), "seed": seed}),
                    file=proc.stdin,
                    flush=True,
                )
                for line in proc.stdout:
                    if line.startswith("OBSERVATION "):
                        obs = Observation(**json.loads(line.removeprefix("OBSERVATION ")))
                        break
                else:
                    raise RuntimeError("worker stopped")
                if model_digest() != digest:
                    raise RuntimeError("model changed")
                result = score_case(case, obs)
                row = dict(
                    case=case.id,
                    seed=seed,
                    arm=arm,
                    model=MODEL,
                    digest=digest,
                    params=SETTINGS.model_dump(),
                    suite=fingerprint,
                    plan=plan.fingerprint,
                    result=result.model_dump(mode="json"),
                    observation=vars(obs),
                )
                print(json.dumps(row), file=out, flush=True)
                print(case.id, seed, arm, result.passed, result.seconds, flush=True)
    finally:
        for proc in workers.values():
            proc.stdin.close()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--original", action="store_true", help="Repeat the original 15 requests")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[401, 402])
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        asyncio.run(worker(args.plan))
    elif not all((args.before, args.after, args.out)):
        parser.error("supply --before, --after and --out")
    else:
        measure(args)
