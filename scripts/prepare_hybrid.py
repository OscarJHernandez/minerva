"""Generate label-free, local selector observations for --hybrid-tools."""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from minerva_api.agent.evaluation.cases import SUITES, load_suite
from minerva_api.agent.evaluation.discovery import Catalog
from minerva_api.agent.evaluation.hybrid import digest
from probe_tool_choice import select


async def prepare(prompts, python, model):
    docs = Catalog(include_core=True).documents
    prompts = list(dict.fromkeys(prompts))
    raw = json.dumps([docs, prompts])
    started = time.monotonic()
    encoded = json.loads(
        subprocess.run(  # noqa: S603 - fixed local script, public evaluation inputs
            [str(python), str(Path(__file__).with_name("encode_discovery.py"))],
            input=raw.encode(),
            stdout=subprocess.PIPE,
            timeout=300,
            check=True,
        ).stdout
    )
    if encoded["sha256"] != digest(raw):
        raise ValueError("encoder inputs changed")
    rows = {}
    for prompt, scores in zip(prompts, encoded["scores"], strict=True):
        vote, status = await select(model, prompt)
        if status != "stop":
            raise ValueError("incomplete selector vote")
        rows[digest(prompt)] = [vote, scores]
    return {
        "catalog": digest(json.dumps(docs)),
        "encoder": encoded["revision"],
        "model": model,
        "rows": rows,
        "preparation_seconds": round(time.monotonic() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--suite", choices=SUITES, default="registry")
    source.add_argument("--original", action="store_true", help="Repeat the original 15 requests")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--encoder-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.original:
        from compare_research import requests

        cases = requests(True)
    else:
        cases = load_suite(args.suite)
    prompts = [t.prompt for c in cases for t in c.turns()]
    args.out.write_text(json.dumps(asyncio.run(prepare(prompts, args.encoder_python, args.model))))
