"""Does the model's tool-call output survive the host? Host-run only (never CI, needs your Ollama).

Sends a fixed set of tool-call prompts to an Ollama base URL and reports how many calls come back as a usable
JSON object for the right tool, with constrained arguments off and on (the re-ask of `agent/constrained.py`,
the same request the loop makes). Nothing mathematical is run: only the shape of the call is counted.

    uv run python scripts/template_check.py --base-url http://HOST:11434 --model NAME [--repeat 5] [--json-out F]

The address is never printed or written; the report names the model only as given on the command line.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from minerva_api.agent.constrained import notice, parse_arguments, schema_of
from minerva_api.agent.llm import OllamaClient
from minerva_api.agent.tools import TOOLS

# (user prompt, the tool the call must name). Fixed: change them and the numbers are not comparable.
PROMPTS: tuple[tuple[str, str], ...] = (
    (r"Simplify $\frac{x^2-1}{x-1}$.", "simplify"),
    (r"Differentiate $x^3 \sin x$ with respect to x.", "differentiate"),
    (r"Give the Taylor series of $\cos x$ about 0 up to order 4.", "series"),
    (r"Find an antiderivative of $x \cos x$ with respect to x.", "integrate"),
    (r"Is $\sin^2 x + \cos^2 x = 1$ an identity?", "check_identity"),
    (
        r"Derive the equations of motion of $L = \frac{1}{2} m \dot{x}^2 - \frac{1}{2} k x^2$ in x.",
        "analyze_lagrangian",
    ),
)


async def one(client: OllamaClient, prompt: str, tool: str, constrained: bool) -> str:
    """'ok' (usable object for the right tool), 'wrong_tool', 'unusable' or 'no_call'."""
    messages = [{"role": "user", "content": prompt}]
    calls: list[Any] = []
    async for chunk in client.chat(
        messages,
        [t.schema() for t in TOOLS.values() if t.name == tool or t.name in {p[1] for p in PROMPTS}],
    ):
        calls.extend(chunk.tool_calls)
    if not calls:
        return "no_call"
    first = calls[0]
    if first.name != tool:
        return "wrong_tool"
    if not first.malformed:
        return "ok"
    if not constrained:
        return "unusable"
    schema = schema_of(TOOLS[tool])
    text = ""
    ask = [*messages, {"role": "user", "content": notice(tool, schema)}]
    async for chunk in client.with_schema(schema).chat(ask, []):
        text += chunk.text
    return "ok" if parse_arguments(text) is not None else "unusable"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--json-out")
    args = ap.parse_args()
    client = OllamaClient(
        args.base_url, args.model, 180.0, think=args.think, constrained_tools=True
    )
    report: dict[str, Any] = {
        "model": args.model,
        "repeat": args.repeat,
        "think": args.think,
        "runs": {},
    }
    for constrained in (False, True):
        counts: dict[str, int] = {}
        for prompt, tool in PROMPTS:
            for _ in range(args.repeat):
                try:
                    outcome = await one(client, prompt, tool, constrained)
                except Exception as exc:  # a host problem is a result, not a crash
                    outcome = f"host_error:{type(exc).__name__}"
                counts[outcome] = counts.get(outcome, 0) + 1
        total = sum(counts.values())
        report["runs"]["constrained" if constrained else "plain"] = {
            "total": total,
            "outcomes": counts,
        }
        print(
            f"constrained={'on ' if constrained else 'off'}  usable {counts.get('ok', 0)}/{total}  {json.dumps(counts, sort_keys=True)}"
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
