"""A whole run: every backend on every problem, judged, scored, written to disk and added to the history.

Layout of a run folder (`qa-runs/<run_id>/`, git-ignored):

    problems.jsonl          the problems exactly as drawn (text, images, references): replay with --problems-file
    sessions/<backend>/<problem>.json   the full session: turns, Minerva's stored messages, counters, verdict
    sessions/<backend>/<problem>.md     the same conversation, readable
    scores.jsonl            one score per session
    summary.json            meta, per-model and per-subject aggregates
    report.md               the report (results, head to head, trends, what to fix)

The history (`qa-runs/history.jsonl` by default) gets one line per backend.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .actors import Judge, JudgeInput, Student, Verdict
from .metrics import (
    SessionScore,
    append_history,
    history_entry,
    read_history,
    score,
    summarize,
)
from .minerva import MinervaBackend, prepare_backends
from .problems import Problem
from .report import render
from .session import Session, counters, run_session

Progress = Callable[[str], None]


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:120]


def git_commit(repo: Path | None = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=repo,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


async def run_all(
    problems: Sequence[Problem],
    backends: Sequence[MinervaBackend],
    student: Student,
    judge: Judge,
    *,
    out: Path,
    history: Path,
    seed: int,
    max_turns: int = 6,
    parallel: int = 2,
    missing: dict[str, str] | None = None,
    progress: Progress = print,
    mode: str = "tutor",
) -> dict[str, Any]:
    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%d-%H%M%S")
    folder = out / run_id
    (folder / "sessions").mkdir(parents=True, exist_ok=True)
    with (folder / "problems.jsonl").open("w", encoding="utf-8") as handle:
        for p in problems:
            handle.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")

    gate = asyncio.Semaphore(max(1, parallel))
    total = len(problems) * len(backends)
    done = 0

    async def one(backend: MinervaBackend, problem: Problem) -> tuple[Session, Verdict | None]:
        nonlocal done
        async with gate:
            session = await run_session(problem, student, backend, max_turns=max_turns)
            verdict: Verdict | None
            try:
                verdict = await judge.grade(
                    JudgeInput(
                        problem=problem, transcript=session.transcript(), counters=counters(session)
                    )
                )
            except Exception as exc:  # a failed judgment is recorded, the session is kept
                verdict = None
                session.note = (session.note + f" judge: {type(exc).__name__}").strip()
        _write_session(folder, session, verdict)
        done += 1
        progress(
            f"[{done}/{total}] {backend.label} {problem.subject} {problem.id}: "
            f"{verdict.outcome if verdict else 'unjudged'} after {session.end_reason}"
        )
        return session, verdict

    await prepare_backends(backends)  # labels settle before any parallel session starts
    results = await asyncio.gather(*(one(b, p) for b in backends for p in problems))
    for backend in backends:
        await backend.close()

    scores = [score(s, v) for s, v in results]
    with (folder / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for sc in scores:
            handle.write(json.dumps(asdict(sc), ensure_ascii=False) + "\n")

    identities: dict[str, dict[str, Any]] = {}
    for session, _ in results:
        identities.setdefault(session.backend, session.model or {})
    meta: dict[str, Any] = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "minerva_commit": git_commit(),
        "student_model": student.model,
        "judge_model": judge.model,
        "seed": seed,
        "max_turns": max_turns,
        "mode": mode,
        "subjects": sorted({p.subject for p in problems}),
        "problems": len(problems),
        "backends": identities,
        "cost": _cost(student, judge),
    }
    summary = summarize(scores)
    entries = history_entry(run_id, meta, scores)
    append_history(history, entries)
    report = render(meta, summary, scores, read_history(history), entries, missing)
    (folder / "summary.json").write_text(
        json.dumps({"meta": meta, "missing": missing or {}, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    (folder / "report.md").write_text(report, encoding="utf-8")
    progress(f"report: {folder / 'report.md'}")
    return {"run_id": run_id, "folder": str(folder), "summary": summary}


def _cost(student: Student, judge: Judge) -> str:
    parts = []
    for role, actor in (("student", student), ("judge", judge)):
        u = actor.usage
        if not u.calls:
            continue
        dollars = u.cost(actor.model)
        price = f", about ${dollars:.2f}" if dollars is not None else ""
        parts.append(
            f"{role} {u.calls} calls, {u.input_tokens} in / {u.output_tokens} out tokens{price}"
        )
    return "; ".join(parts)


def _write_session(folder: Path, session: Session, verdict: Verdict | None) -> None:
    where = folder / "sessions" / safe_name(session.backend)
    where.mkdir(parents=True, exist_ok=True)
    stem = safe_name(session.problem.id)
    doc = session.to_json()
    doc["verdict"] = verdict.model_dump() if verdict else None
    (where / f"{stem}.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    head = [
        f"# {session.problem.id} ({session.problem.subject}) with {session.backend}",
        "",
        f"End: {session.end_reason}. Verdict: {verdict.outcome if verdict else 'none'}"
        + (f", answer {verdict.answer_correct}. {verdict.summary}" if verdict else ""),
        "",
    ]
    if verdict and verdict.fix_suggestion:
        head += [f"Fix suggestion: {verdict.fix_suggestion}", ""]
    if session.problem.text:
        head += ["## Problem", "", session.problem.text, ""]
    (where / f"{stem}.md").write_text(
        "\n".join(head) + "\n" + session.transcript() + "\n", encoding="utf-8"
    )


def rerender(folder: Path, history: Path) -> str:
    """Rebuild a run's report from its files (after editing the report code, or to refresh the trends)."""
    doc = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    scores = [
        SessionScore(**json.loads(line))
        for line in (folder / "scores.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = doc["meta"]
    all_history = read_history(history)
    entries = [h for h in all_history if h.get("run_id") == meta["run_id"]] or history_entry(
        meta["run_id"], meta, scores
    )
    report = render(meta, doc["summary"], scores, all_history, entries, doc.get("missing"))
    (folder / "report.md").write_text(report, encoding="utf-8")
    return report
