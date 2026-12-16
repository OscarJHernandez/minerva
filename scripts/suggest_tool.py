"""Experimental single-request selector. Reads a request on stdin, prints tool names only."""

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from minerva_api.agent.evaluation.discovery import Catalog
from minerva_api.agent.evaluation.fusion import SIGNALS, signals
from probe_tool_choice import select


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument(
        "--encoder-python",
        type=Path,
        required=True,
        help="Local Python with torch, transformers and cached MiniLM",
    )
    args = parser.parse_args()
    raw_request = sys.stdin.read(4097)
    prompt = raw_request.strip()
    if not prompt or len(raw_request) > 4096:
        parser.error("provide a single request of at most 4096 characters")
    script = Path(__file__).resolve()
    index = Catalog(include_core=True)
    raw = json.dumps([index.documents, [prompt]]).encode()
    encoded = json.loads(
        subprocess.run(  # noqa: S603 - fixed local encoder script, no shell
            [str(args.encoder_python), str(script.with_name("encode_discovery.py"))],
            input=raw,
            stdout=subprocess.PIPE,
            timeout=120,
            check=True,
        ).stdout
    )
    if encoded["sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("encoder input mismatch")
    vote, status = await select(args.model, prompt)
    if status != "stop":
        raise RuntimeError("local model did not complete selection")
    config = json.loads((script.parents[1] / "docs/reliability/fusion-config.json").read_text())
    if config["signals"] != list(SIGNALS):
        raise ValueError("configuration signals changed")
    result = signals(index, prompt, encoded["scores"][0], vote).combine(config["weights"])
    print(
        json.dumps(
            {
                "suggestion": result.choose(*config["gate"]),
                "shortlist": result.ranking[:3],
                "relative_margin": round(result.margin, 3),
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
