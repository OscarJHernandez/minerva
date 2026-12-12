"""Render a local HTML report from Minerva JSON logs. No network assets or raw traces."""

from __future__ import annotations

import argparse
import fileinput
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def table(title: str, headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    head = "".join(f"<th>{escape(key)}</th>" for key in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<h3>{escape(title)}</h3><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def rate(n: int, total: int) -> str:
    return f"{n}/{total} ({n / total:.1%})" if total else "—"


def percentile(records: list[Record], field: str, fraction: float) -> str:
    values = sorted(r[field] for r in records if isinstance(r.get(field), int) and r[field] >= 0)
    return f"{values[math.ceil(len(values) * fraction) - 1]:,}" if values else "—"


def summarize(lines: Iterable[str]) -> str:
    # Select fields before storing anything. Join by trace, not line order (multiple workers).
    turns: dict[str, Record] = {}
    agents: dict[str, Record] = {}
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if (
            not isinstance(event, dict)
            or not isinstance(trace := event.get("trace_id"), str)
            or not trace
        ):
            continue
        if event.get("event") == "chat_turn":
            turns[trace] = {
                k: event.get(k)
                for k in (
                    "provider",
                    "model",
                    "stop_reason",
                    "status",
                    "duration_ms",
                    "first_token_ms",
                    "cost_usd",
                )
            }
        elif event.get("event") == "agent.completed":
            agents[trace] = {
                k: event.get(k)
                for k in (
                    "llm_ms",
                    "tool_ms",
                    "queue_ms",
                    "verify_ms",
                    "formulas",
                    "formulas_with_evidence",
                    "tools_called",
                    "failed_tools",
                    "declined_tools",
                )
            }
    if not turns:
        return "<p>No chat turns found.</p>"
    matched = [agents[t] for t in turns if t in agents]
    requests = list(turns.values())
    models: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for turn in requests:
        models[str(turn["provider"] or "unknown"), str(turn["model"] or "unknown")].append(turn)
    rows = []
    for (provider, model), group in sorted(models.items()):
        costs = [
            t["cost_usd"]
            for t in group
            if t["stop_reason"] == "completed"
            and t["status"] == "ok"
            and isinstance(t["cost_usd"], (int, float))
            and math.isfinite(t["cost_usd"])
        ]
        rows.append(
            (
                provider,
                model,
                len(group),
                rate(
                    sum(t["status"] == "error" and t["stop_reason"] != "stopped" for t in group),
                    len(group),
                ),
                percentile(group, "duration_ms", 0.95),
                f"${sum(costs) / len(costs):.5f} ({len(costs)})" if costs else "—",
            )
        )
    out = table(
        "Chat turns",
        [
            "Provider",
            "Model",
            "Turns",
            "Errors excluding stops",
            "p95 ms",
            "Mean reported USD per completed turn (n)",
        ],
        rows,
    )
    stops = Counter(str(t["stop_reason"] or "unknown") for t in requests)
    out += table(
        "Stop reasons",
        ["Reason", "Share"],
        [(key, rate(n, len(requests))) for key, n in stops.most_common()],
    )
    out += f"<p>Agent summaries available for {rate(len(matched), len(turns))} turns. Missing timings are omitted. Queue time is included in tool time.</p>"
    out += table(
        "Latency",
        ["Stage", "Median ms", "p95 ms"],
        [
            (field, percentile(data, field, 0.5), percentile(data, field, 0.95))
            for field, data in [
                ("duration_ms", requests),
                ("first_token_ms", requests),
                ("llm_ms", matched),
                ("tool_ms", matched),
                ("queue_ms", matched),
                ("verify_ms", matched),
            ]
        ],
    )
    formulas = [
        (a["formulas_with_evidence"], a["formulas"])
        for a in matched
        if isinstance(a["formulas"], int) and isinstance(a["formulas_with_evidence"], int)
    ]
    out += (
        "<p>Reply formulas with engine evidence: "
        + rate(sum(n for n, _ in formulas), sum(n for _, n in formulas))
        + ". Evidence coverage does not measure answer correctness.</p>"
    )

    def counts(field: str) -> Counter[str]:
        return Counter(
            name
            for a in matched
            if isinstance(a[field], list)
            for name in set(n for n in a[field] if isinstance(n, str))
        )

    used, failed, declined = (
        counts("tools_called"),
        counts("failed_tools"),
        counts("declined_tools"),
    )
    if used:
        out += table(
            "Tool outcomes per turn",
            ["Tool", "Turns using tool", "With failure", "With decline"],
            [
                (tool, used[tool], rate(failed[tool], used[tool]), rate(declined[tool], used[tool]))
                for tool in sorted(used, key=lambda name: (-failed[name] / used[name], name))
            ],
        )
    return out


def feedback() -> str:
    from minerva_api.db import ChatMessage, make_engine
    from minerva_api.settings import get_settings
    from sqlalchemy import func, select

    # Only the category and its count leave the database. Deleted or replaced replies disappear.
    rating = ChatMessage.content["feedback"].as_string().label("rating")
    engine = make_engine(get_settings().database_url)
    with engine.connect() as conn:
        rows = conn.execute(
            select(rating, func.count())
            .where(ChatMessage.role == "assistant", rating.is_not(None))
            .group_by("rating")
            .order_by("rating")
        )
        return table(
            "Current feedback across all saved answers",
            ["Rating", "Answers"],
            [tuple(row) for row in rows],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="API JSON logs or - for stdin")
    parser.add_argument("--baseline", type=Path, help="earlier log for comparison")
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="also query aggregate ratings in the configured API database",
    )
    args = parser.parse_args()
    print("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Minerva agent health</title><style>body{font:16px system-ui;max-width:70rem;margin:3rem auto;padding:0 1rem;color:#173335}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:.5rem .85rem;text-align:right;border-bottom:1px solid #ccdada}th{background:#e5f4ef}td:first-child,th:first-child{text-align:left}h2{border-top:2px solid #157267;padding-top:1rem}</style><h1>Minerva agent health</h1><h2>Current</h2>""")
    with fileinput.input(args.logs, encoding="utf-8") as lines:
        print(summarize(lines))
    if args.baseline:
        with args.baseline.open() as previous:
            print("<h2>Baseline</h2>", summarize(previous))
    if args.feedback:
        print(feedback())


if __name__ == "__main__":
    main()
