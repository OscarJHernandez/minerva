#!/usr/bin/env python3
"""Grounding suite offline: the real loop with a scripted stand-in model, keyword against hybrid search.

    uv run python scripts/eval_grounding_offline.py                  # print the Markdown report
    uv run python scripts/eval_grounding_offline.py --write          # docs/benchmarks/grounding-offline.{json,md}
    uv run python scripts/eval_grounding_offline.py --check          # fail when the committed report is stale

The report is deterministic (no timing, no host, no model): `--check` compares it whole. The model is a script,
so the numbers are about the retrieval-to-reply pipeline, not about any language model; see
`minerva_api.agent.evaluation.grounding_offline` and docs/retrieval-benchmark.md ("Answer level").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from minerva_api.agent.evaluation import grounding_offline as offline
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

JSON = Path("docs/benchmarks/grounding-offline.json")
MD = Path("docs/benchmarks/grounding-offline.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    ctx = ToolContext(
        engine=Engine(Limits(timeout_seconds=120, max_concurrency=2)), kb=KnowledgeBase.load()
    )
    report = offline.run(ctx)
    text_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    text_md = offline.markdown(report)
    if args.write:
        JSON.write_text(text_json, encoding="utf-8")
        MD.write_text(text_md, encoding="utf-8")
        print(f"wrote {JSON} and {MD}")
        return 0
    if args.check:
        stale = [
            p
            for p, t in ((JSON, text_json), (MD, text_md))
            if not p.exists() or p.read_text(encoding="utf-8") != t
        ]
        if stale:
            print(
                "stale: "
                + ", ".join(map(str, stale))
                + " (run with --write after a reviewed change)"
            )
            return 1
        print("grounding-offline report is up to date")
        return 0
    sys.stdout.write(text_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
