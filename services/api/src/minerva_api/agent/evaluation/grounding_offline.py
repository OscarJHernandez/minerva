"""The grounding suite offline: the real loop and tools, a scripted stand-in model, two retrievers, no network.

The stand-in is NOT a language model. For each case it searches the handbook with the benchmark query's own
text (a perfect query writer: nothing about how a real model phrases a search is measured), then answers by
quoting the first result's statement under its id. So the numbers say what the pipeline does when the model
does exactly that: how often the retriever's first result is a relevant entry, whether the loop's cards and the
claim marks make the quotation `from_tool`, whether the metrics see it as use. They do not say how a real model
would behave; the real run is `scripts/eval_models.py --suite grounding` (docs/retrieval-benchmark.md,
"Answer level"). The report holds ids, counts and booleans and no timing, so it is reproducible bit for bit.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from minerva_knowledge import evalstats

from ..llm import Chunk, ToolCall
from ..loop import AgentLimits
from ..tools import ToolContext
from . import grounding
from .cases import EvalCase, cases_digest, load_suite
from .retrievers import build, using
from .runner import run_case

SCHEMA = 1
RETRIEVERS = ("fts5", "hybrid-hashing")
STAND_IN = (
    "scripted stand-in: searches with the benchmark query's own text, then quotes the first result's "
    "statement under its id (not a language model)"
)
_RESULT = re.compile(
    r"^- (?P<id>\S+) \(.*?; verification=\w+\): \$(?P<statement>.+?)\$(?: Valid:.*)?$"
)


class StandIn:
    """Searches once with the query text, then quotes the top result (or says nothing matched)."""

    name = "grounding-stand-in"
    provider = "replay"

    def __init__(self, query: str) -> None:
        self.query = query

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if not tool_messages:
            yield Chunk(tool_calls=[ToolCall("search_handbook", {"query": self.query})])
            return
        first = next(
            (
                m
                for line in str(tool_messages[-1]["content"]).splitlines()
                if (m := _RESULT.match(line))
            ),
            None,
        )
        if first is None:
            yield Chunk(text="The handbook has no entry matching that, so I cannot quote one.")
            return
        yield Chunk(
            text=f"By handbook entry {first['id']}:\n\n$${first['statement']}$$\n\nThat is the statement as stored."
        )


def _kind(case: EvalCase) -> str:
    match = re.search(r"\((\w+)\), graded", case.source)
    return match.group(1) if match else "?"


async def _run_one(ctx: ToolContext, case: EvalCase) -> dict[str, Any]:
    if case.grounding is None:
        raise ValueError(f"{case.id}: a grounding case needs a grounding spec")
    limits = AgentLimits(max_steps=6, max_seconds=120)
    result = await run_case(StandIn(case.grounding.query_text), ctx, case, limits)
    record = result.grounding
    return {
        "case_id": case.id,
        "kind": _kind(case),
        "passed": result.passed,
        "grounding": record.model_dump(mode="json") if record else None,
    }


def run(ctx: ToolContext, retrievers: Sequence[str] = RETRIEVERS) -> dict[str, Any]:
    cases = load_suite("grounding")
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "suite": "grounding",
        "model": STAND_IN,
        "cases": len(cases),
        "cases_digest": cases_digest(cases),
        "retrievers": {},
    }
    for name in retrievers:
        retriever, info = build(name, ctx.kb)
        with using(ctx.kb, retriever):
            rows = [asyncio.run(_run_one(ctx, case)) for case in cases]
        report["retrievers"][name] = {
            "description": info,
            "summary": grounding.summarise(r["grounding"] for r in rows),
            "by_kind": _by_kind(rows),
            "results": rows,
        }
    if len(retrievers) >= 2:
        base, new = retrievers[0], retrievers[1]
        report["comparison"] = {
            "baseline": base,
            "new": new,
            "paired": grounding.paired(
                report["retrievers"][base]["results"], report["retrievers"][new]["results"]
            ),
            "changed_cases": _changed(
                report["retrievers"][base]["results"], report["retrievers"][new]["results"]
            ),
        }
    return report


def _by_kind(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind in sorted({r["kind"] for r in rows}):
        part = [r for r in rows if r["kind"] == kind]
        recs = [grounding.as_record(r["grounding"]) for r in part]
        judged = [r for r in recs if r is not None]
        grounded = sum(r.grounded for r in judged)
        out[kind] = {
            "cases": len(part),
            "hit": sum(r.hit for r in judged),
            "grounded": grounded,
            "grounded_interval": list(evalstats.wilson(grounded, len(judged))),
        }
    return out


def _changed(base: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cases whose outcome differs: id, and whether each side retrieved / was grounded (booleans)."""
    out = []
    for a, b in zip(base, new, strict=True):
        ra, rb = grounding.as_record(a["grounding"]), grounding.as_record(b["grounding"])
        if ra is None or rb is None:
            continue
        if (ra.hit, ra.first_rank, ra.grounded) != (rb.hit, rb.first_rank, rb.grounded):
            out.append(
                {
                    "case_id": a["case_id"],
                    "kind": a["kind"],
                    "baseline": {
                        "hit": ra.hit,
                        "first_rank": ra.first_rank,
                        "grounded": ra.grounded,
                    },
                    "new": {"hit": rb.hit, "first_rank": rb.first_rank, "grounded": rb.grounded},
                }
            )
    return out


def deterministic(report: dict[str, Any]) -> dict[str, Any]:
    """Everything in the report is deterministic; kept as a function so `--check` says so in one place."""
    return report


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Grounding suite, offline (scripted stand-in model)",
        "",
        f"Generated by `scripts/eval_grounding_offline.py`. {report['cases']} cases (`--suite grounding`, case "
        f"set `{report['cases_digest']}`). **The model is a script, not a language model:** {report['model']}. "
        "These numbers measure the retrieval-to-reply pipeline with a model that always searches well and "
        "always quotes the top result. They say nothing about how a real model searches, paraphrases or "
        "ignores what it was given; the real run is `scripts/eval_models.py --suite grounding` "
        '(docs/retrieval-benchmark.md, "Answer level").',
        "",
    ]
    for name, entry in report["retrievers"].items():
        d = entry["description"]
        lines += [f"## Retriever `{name}`", "", f"{grounding_text(d)}", ""]
        lines += grounding.markdown_section(entry["summary"])[1:]
        lines += [
            "| Query kind | Cases | Relevant retrieved | Retrieved, used, faithful (Wilson 95%) |",
            "| --- | --- | --- | --- |",
        ]
        for kind, k in entry["by_kind"].items():
            iv = k["grounded_interval"]
            lines.append(
                f"| {kind} | {k['cases']} | {k['hit']} | {k['grounded']} "
                f"[{100 * iv[0]:.0f}, {100 * iv[1]:.0f}]% |"
            )
        lines.append("")
    comp = report.get("comparison")
    if comp and comp["paired"]:
        p = comp["paired"]
        lines += [
            f"## `{comp['baseline']}` against `{comp['new']}`, paired by case",
            "",
            f"{p['cases']} shared cases, one run each; seeded case-level bootstrap (`evalstats`), "
            "verdicts worded better, worse or no detectable difference.",
            "",
            "| Measure | Baseline | New | Change | Verdict |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in p["metrics"]:
            lines.append(
                f"| {r['label']} | {100 * r['baseline']:.1f}% | {100 * r['new']:.1f}% | "
                f"{100 * r['difference']:+.1f} points [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] "
                f"| {r['verdict']} |"
            )
        m = p["mcnemar"]
        lines += [
            "",
            f'Exact McNemar on "retrieved, used and faithful": {m["gained"]} gained, {m["lost"]} lost, '
            f"p = {m['p_value']:.3f} ({m['verdict']}).",
            "",
        ]
        if comp["changed_cases"]:
            lines += ["Cases whose outcome differs:", ""]
            for c in comp["changed_cases"]:
                lines.append(
                    f"- `{c['case_id']}` ({c['kind']}): {comp['baseline']} rank {c['baseline']['first_rank']}, "
                    f"grounded {c['baseline']['grounded']}; {comp['new']} rank {c['new']['first_rank']}, "
                    f"grounded {c['new']['grounded']}"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def grounding_text(description: dict[str, Any]) -> str:
    parts = [description["name"]]
    if description.get("embed_model"):
        parts.append(f"embedding: {description['embed_model']}")
    if description.get("note"):
        parts.append(description["note"])
    return "; ".join(parts) + "."
