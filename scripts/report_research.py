"""Rescore paired research runs with one evaluator. Publish only aggregate counts and case IDs."""

import argparse
import json
import statistics
from pathlib import Path

from bench_tool_discovery import paired
from bench_tool_fusion import grouped_difference
from compare_research import MODEL, SETTINGS, requests, schedule
from minerva_api.agent.evaluation.cases import cases_digest
from minerva_api.agent.evaluation.score import Observation, score_case
from minerva_api.agent.toolsets import group_of
from report_hybrid import extract
from research_outputs import output_matches, references

METRICS = (
    "passed",
    "offered",
    "reached",
    "arguments",
    "card",
    "completed",
    "completed_with_ok_tool",
    "used_loader",
    "unsupported_language",
    "tool_failure",
    "parse_error",
    "matching_output",
)


def matched(cases, seeds, rows):
    """Reject partial runs and mixed settings before computing any paired differences."""
    expected = list(schedule(cases, seeds))
    if len(rows) != len(expected):
        raise ValueError("incomplete run")
    fingerprint = cases_digest(cases)
    if not rows or len({(r["plan"], r["digest"]) for r in rows}) != 1:
        raise ValueError("different model weights or selector observations")
    for row, (case, seed, arm) in zip(rows, expected, strict=True):
        if (row["case"], row["seed"], row["arm"]) != (case.id, seed, arm):
            raise ValueError("missing, duplicate or misordered case")
        if (
            row["suite"] != fingerprint
            or row["params"] != SETTINGS.model_dump()
            or row["model"] != MODEL
            or row["result"]["expected_tool"] != case.expected_tool
            or row["result"]["case_id"] != case.id
        ):
            raise ValueError("case or settings changed")
    return expected


def summarize(pairs):
    report = {"pairs": len(pairs)}
    for metric in METRICS:
        before = [p["before"][metric] for p in pairs]
        after = [p["after"][metric] for p in pairs]
        counts = paired(before, after)
        # Repeated seeds for one task are correlated. Never use an independent test on pooled turns.
        if len({p["seed"] for p in pairs}) > 1:
            del counts["exact_two_sided_p"]
        report[metric] = {"before": sum(before), "after": sum(after), **counts}
    report["median_seconds_delta"] = round(
        statistics.median(p["after"]["seconds"] - p["before"]["seconds"] for p in pairs), 3
    )
    return report


def report(rows, seeds, original=False):
    cases = requests(original)
    expected = matched(cases, seeds, rows)
    reference = references(cases)
    pairs = {}
    targets = []
    for row, (case, seed, arm) in zip(rows, expected, strict=True):
        key = case.id, seed
        if key not in pairs:
            targets.append((case.id, {case.expected_tool}))
            pairs[key] = {
                "case": case.id,
                "group": group_of(case.expected_tool) or "core",
                "seed": seed,
            }
        result = score_case(case, Observation(**row["observation"]))
        scored = extract(row | {"result": result.model_dump(mode="json")})
        trace = (row["observation"].get("final") or {}).get("trace", [])
        scored["tool_failure"] = result.tool_failures > 0
        scored["parse_error"] = any(step["status"] == "parse_error" for step in trace)
        scored["matching_output"] = output_matches(case, reference[case.id], row["observation"])
        pairs[key][arm] = {m: scored[m] for m in METRICS} | {
            "seconds": result.seconds,
            "failure": result.failure_class.value if result.failure_class else None,
        }
    data = list(pairs.values())
    return {
        "model": MODEL,
        "digest": rows[0]["digest"],
        "settings": SETTINGS.model_dump(),
        "suite": rows[0]["suite"],
        "plan": rows[0]["plan"],
        "combined": summarize(data),
        "strict_by_group": grouped_difference(
            targets, [p["before"]["passed"] for p in data], [p["after"]["passed"] for p in data]
        ),
        "by_seed": {str(seed): summarize([p for p in data if p["seed"] == seed]) for seed in seeds},
        "details": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[401, 402])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.observations.open() as stream:
        result = report([json.loads(line) for line in stream], args.seeds, args.original)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
