"""Publish paired counts only. Never copy prompts, raw model output or reasoning to reports."""

import argparse
import json
import statistics
from pathlib import Path

from bench_tool_discovery import paired
from minerva_api.agent.evaluation.cases import cases_digest, load_suite
from minerva_api.agent.evaluation.score import Observation, score_case
from minerva_api.agent.toolsets import group_of


def summarize(rows):
    results = {}
    for metric in (
        "passed",
        "completed",
        "offered",
        "reached",
        "arguments",
        "card",
        "completed_with_ok_tool",
        "used_loader",
        "unsupported_language",
        "output_limit",
    ):
        left = [row["auto"][metric] for row in rows]
        right = [row["hybrid"][metric] for row in rows]
        results[metric] = {"auto": sum(left), "hybrid": sum(right), **paired(left, right)}
    for metric in ("seconds", "tokens_in", "tokens_out", "llm_calls"):
        matched = [
            (r["auto"][metric], r["hybrid"][metric])
            for r in rows
            if r["auto"][metric] is not None and r["hybrid"][metric] is not None
        ]
        if matched:
            results[metric] = {
                "n": len(matched),
                "auto_median": statistics.median(a for a, b in matched),
                "hybrid_median": statistics.median(b for a, b in matched),
                "median_difference": round(statistics.median(b - a for a, b in matched), 3),
            }
    return {"pairs": len(rows), **results}


def extract(data):
    r = data["result"]
    t = r["turn_checks"][0]
    o = data["observation"]
    final = o["final"] or {}
    successful = [
        s["name"]
        for s in final.get("trace", [])
        if s.get("status") == "ok" and s["name"] != "load_tools"
    ]
    return {
        "passed": r["passed"],
        "completed": r["completed"],
        "offered": t["offered"] is True,
        "reached": t["reached"] is True,
        "arguments": t["arguments"] is True,
        "card": t["card"] is True,
        "used_loader": "load_tools" in r["tools"],
        "successful_tools": successful,
        "completed_with_ok_tool": bool(
            successful and r["completed"] and final.get("text", "").strip()
        ),
        "unsupported_language": t["verification_language"] is False,
        "output_limit": r["stop_reason"] == "output_limit",
        "stop_reason": r["stop_reason"],
        "seconds": r["seconds"],
        "llm_calls": r["llm_calls"],
        "tokens_in": r["tokens_in"],
        "tokens_out": r["tokens_out"],
    }


def compare_suite(suite, replay, turns):
    cases = load_suite(suite)
    expected = {c.id: c.expected_tool for c in cases}
    if set(replay) != expected.keys():
        raise ValueError("incomplete replay")
    for record in replay.values():
        if (
            record["changed"] == record["equal_requests"]
            or not record["equal_evidence"]
            or not all(
                record[arm]["card"] and record[arm]["arguments"] for arm in ("auto", "hybrid")
            )
        ):
            raise ValueError("replay parity failed")
    if len({json.dumps([r["model"], r["params"], r["seed"]], sort_keys=True) for r in turns}) > 1:
        raise ValueError("unmatched models, seeds or parameters")
    pairs = {}
    for data in turns:
        key = data["case"]
        if (
            key not in replay
            or not replay[key]["changed"]
            or data["changed"] is not True
            or type(data["hybrid"]) is not bool
            or data["result"]["case_id"] != key
            or data["result"]["expected_tool"] != expected[key]
        ):
            raise ValueError("unexpected live row")
        arm = "hybrid" if data["hybrid"] else "auto"
        row = pairs.setdefault(
            key, {"case": key, "group": group_of(data["result"]["expected_tool"]), "first": arm}
        )
        if arm in row:
            raise ValueError("duplicate arm")
        row[arm] = extract(data)
    if set(pairs) != {k for k, v in replay.items() if v["changed"]} or any(
        not {"auto", "hybrid"} <= row.keys() for row in pairs.values()
    ):
        raise ValueError("missing live comparison")
    if len({t["plan"] for t in turns}) != 1:
        raise ValueError("inconsistent selector observations")
    return {
        "case_digest": cases_digest(cases),
        "plan": turns[0]["plan"],
        "replay": {
            "cases": len(cases),
            "same_requests": len(cases) - len(pairs),
            **{
                arm + "_offered": sum(r[arm]["offered"] for r in replay.values())
                for arm in ("auto", "hybrid")
            },
        },
        "live": summarize(list(pairs.values())),
        "details": list(pairs.values()),
    }


def rescore(suite, turns):
    """Apply one scorer revision to both arms, keeping the recorded agent output fixed."""
    cases = {c.id: c for c in load_suite(suite)}
    rows = []
    for t in turns:
        case = cases[t["case"]]
        if t["result"]["case_id"] != case.id or t["result"]["expected_tool"] != case.expected_tool:
            raise ValueError("case changed since recording")
        scored = score_case(case, Observation(**t["observation"]))
        rows.append(t | {"result": scored.model_dump(mode="json")})
    return rows


def shared_controls(suite, comparison, turns):
    """Report one observed answer for each unchanged paraphrase or core request, never a pair."""
    changed = {row["case"] for row in comparison["details"]}
    expected = {
        case.id: case.expected_tool
        for case in load_suite(suite)
        if case.id not in changed and (suite == "hybrid_probes" or not group_of(case.expected_tool))
    }
    details = {}
    for turn in turns:
        key = turn["case"]
        if (
            key not in expected
            or key in details
            or turn["hybrid"] is not False
            or turn["changed"] is not False
            or turn["plan"] != comparison["plan"]
        ):
            raise ValueError("unexpected control or mismatched selector")
        details[key] = {"tool": expected[key], **extract(turn)}
    if details.keys() != expected.keys():
        raise ValueError("incomplete controls")
    return {
        "cases": len(details),
        **{
            k: sum(row[k] for row in details.values())
            for k in (
                "offered",
                "reached",
                "arguments",
                "card",
                "completed",
                "passed",
                "completed_with_ok_tool",
            )
        },
        "details": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hybrid_probes", "registry"):
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            nargs=2,
            required=True,
            metavar=("REPLAY", "TURNS"),
        )
    parser.add_argument(
        "--shared", nargs=2, type=Path, metavar=("UNCHANGED_PROBES", "UNCHANGED_CORE")
    )
    args = parser.parse_args()
    shared = vars(args).pop("shared")
    control_files = dict(zip(("hybrid_probes", "registry"), shared, strict=True)) if shared else {}
    output = {}
    settings = set()
    for suite, (replay_path, turn_path) in vars(args).items():
        turns = [json.loads(line) for line in turn_path.read_text().splitlines()]
        controls = []
        if suite in control_files:
            controls = [json.loads(line) for line in control_files[suite].read_text().splitlines()]
        settings.update(
            json.dumps({k: t[k] for k in ("model", "params", "seed")}, sort_keys=True)
            for t in turns + controls
        )
        output[suite] = compare_suite(
            suite, json.loads(replay_path.read_text()), rescore(suite, turns)
        )
        if suite in control_files:
            output[suite]["controls"] = shared_controls(
                suite, output[suite], rescore(suite, controls)
            )
    if len(settings) != 1:
        raise ValueError("unmatched models, seeds or parameters")
    output["settings"] = json.loads(settings.pop())
    output["combined"] = summarize(
        output["hybrid_probes"]["details"] + output["registry"]["details"]
    )
    print(json.dumps(output, indent=2))
