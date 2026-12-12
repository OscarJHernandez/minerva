"""Render the existing offline run for GitHub Actions without replaying the suite twice."""

import json
from pathlib import Path
from typing import Any


def metrics(offline: dict[str, Any], verification: dict[str, Any]) -> dict[str, int]:
    summary = offline["summary"]
    cases = [row["deterministic"] for row in offline["results"]]
    rows = verification["deterministic"]["rows"]
    return {
        "Offline trajectories": int(summary["trajectories"]),
        "Mathematically correct trajectories": int(summary["math_ok"]),
        "Invalid tool calls": int(summary["invalid_calls"]),
        "Stopped for repeated calls": sum(c["stop_reason"] == "repeated_calls" for c in cases),
        "Unsupported claims": int(summary["unsupported_claims"]),
        "Unparsed claims": int(summary["unparsed_claims"]),
        "Estimated input tokens": int(summary["est_tokens_in"]),
        "Verification problems": sum(int(r["problems"]) for r in rows),
        "False accepts": sum(int(r["false_accepts"]) for r in rows),
        "Incorrect answers accepted": sum(int(r["incorrect_accepted"]) for r in rows),
        "False rejects": sum(int(r["false_rejects"]) for r in rows),
    }


def comparison(directory: Path, replay: dict[str, Any]) -> str:
    def read(name: str) -> dict[str, Any]:
        return json.loads((directory / f"{name}.json").read_text())

    old = metrics(read("orchestration-offline-baseline"), read("verification-summary-baseline"))
    new = metrics(replay, read("verification-summary"))
    lines = [
        "### Minerva reliability",
        "",
        "Offline replay versus the published baselines. Verification counts come from the snapshot checked by the Python job. Corpus sizes can differ.",
        "",
        "| Metric | Baseline | PR | Change |",
        "|---|---:|---:|---:|",
    ]
    for label, value in new.items():
        delta = value - old[label]
        lines.append(f"| {label} | {old[label]:,} | {value:,} | {delta:+,} |")
    return "\n".join(lines) + "\n"
