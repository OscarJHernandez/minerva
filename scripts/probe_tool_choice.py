"""Diagnostic local model selector. A fixed catalog isolates tool intent from argument generation."""

import argparse
import asyncio
import hashlib
import json

from bench_tool_discovery import intents, probes
from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.llm import LLMError, OllamaClient
from minerva_api.agent.tools import TOOLS


def requests(suite):
    if suite in ("fusion", "core_audit"):
        from bench_tool_fusion import core_audit, datasets

        for rows in (core_audit() if suite == "core_audit" else datasets()).values():
            for prompt, _ in rows:
                yield None, prompt
    elif suite == "registry":
        for case in load_suite("registry"):
            yield case.expected_tool, case.prompt
    else:
        for _, targets, prompt in intents() if suite == "paraphrases" else probes():
            yield next(iter(targets), "none"), prompt


async def select(model, prompt):
    names = sorted(TOOLS)
    catalog = "\n".join(f"{name} - {TOOLS[name].description[:120]}" for name in names)
    system = (
        "Select the single most relevant Minerva operation for this research request. "
        "If multiple steps are needed select the first. Choose none if no operation applies. "
        "Return only the JSON object.\n" + catalog
    )
    client = OllamaClient(
        "http://127.0.0.1:11434",
        model,
        temperature=0,
        seed=7,
        think=False,
        options={"num_ctx": 16384, "num_predict": 64},
        output_format={
            "type": "object",
            "properties": {"tool": {"type": "string", "enum": [*names, "none"]}},
            "required": ["tool"],
            "additionalProperties": False,
        },
    )
    text = ""
    status = "missing"
    choice = None
    try:
        async for chunk in client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            [],
        ):
            text += chunk.text
            if chunk.usage:
                status = chunk.usage.finish_reason
        choice = json.loads(text)["tool"]
        if choice not in [*names, "none"]:
            choice = None
            status = "invalid"
    except LLMError as error:
        status = error.kind
    except (ValueError, TypeError, KeyError):
        if status != "length":
            status = "invalid"
    return choice, status


async def run(model, suite):
    for expected, prompt in requests(suite):
        choice, status = await select(model, prompt)
        print(
            json.dumps(
                {
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "selected": choice,
                    "status": status,
                }
                if suite in ("fusion", "core_audit")
                else {"expected": expected, "selected": choice, "status": status}
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--suite",
        choices=["registry", "paraphrases", "challenge", "fusion", "core_audit"],
        default="registry",
    )
    args = parser.parse_args()
    asyncio.run(run(args.model, args.suite))
