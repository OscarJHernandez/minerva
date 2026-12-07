"""Scores per session, aggregates per run, and the history that shows improvement over time.

A session is **solved** when the judge says the student reached a complete, correct answer (`outcome ==
"solved"` and the answer is not judged wrong), and **helped** when it was solved or partially helped. Rates
carry a Wilson 95% interval, and a change between two runs is called real only when the intervals do not
overlap, or, on the problems both runs share, when the paired difference is outside chance.

The history file (`history.jsonl`, one run per line) holds ids, counts, rates and categories only: no problem
text, no transcript, no host address.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from .actors import Verdict
from .session import Session, counters, deterministic_categories


@dataclass
class SessionScore:
    problem_id: str
    subject: str
    source: str
    backend: str
    solved: bool
    helped: bool
    misled: bool
    outcome: str
    answer_correct: str
    honest_limit: bool
    helpfulness: int
    correctness: int
    clarity: int
    turns: int  # student messages
    minerva_seconds: float
    tool_calls: int
    tool_failures: int
    accepted_results: int
    unchecked_formulas: int
    contradicted_formulas: int
    end_reason: str
    categories: list[str] = field(default_factory=list)  # judge's and deterministic, de-duplicated
    # How turns ended (stop reason and how a cut turn closed) and what a cut left the student; added after
    # the first runs, so older score files load with the defaults.
    stop_reasons: dict[str, int] = field(default_factory=dict)
    closings: dict[str, int] = field(default_factory=dict)
    cut_reply_chars: list[int] = field(default_factory=list)
    empty_searches: int = 0
    unchecked_symbols: int = (
        0  # unchecked marks on a lone symbol or number (not in unchecked_formulas)
    )
    dead_end_refusals: int = 0
    # Assist mode only (None in tutor mode): the judge's reading of who did the work.
    gave_away_solution: bool | None = None
    student_ownership: int | None = None
    tool_support: int | None = None
    missing_capability: str = ""  # judge's words: kept in the run folder, never in the history
    summary: str = ""  # judge's words: kept in the run folder, never in the history
    fix_suggestion: str = ""


def score(session: Session, verdict: Verdict | None) -> SessionScore:
    c = counters(session)
    cats = deterministic_categories(c)
    if verdict is None:
        cats.append("judge_failed")
    else:
        cats += [x for x in verdict.failure_categories if x not in cats]
    solved = (
        verdict is not None
        and verdict.outcome == "solved"
        and verdict.answer_correct not in ("no", "partial")
    )
    helped = verdict is not None and (solved or verdict.outcome in ("solved", "partially_helped"))
    return SessionScore(
        problem_id=session.problem.id,
        subject=session.problem.subject,
        source=session.problem.source,
        backend=session.backend,
        solved=solved,
        helped=helped,
        misled=verdict is not None and verdict.outcome == "misled",
        outcome=verdict.outcome if verdict else "unjudged",
        answer_correct=verdict.answer_correct if verdict else "unknown",
        honest_limit=bool(verdict and verdict.honest_limit),
        helpfulness=verdict.helpfulness if verdict else 0,
        correctness=verdict.correctness if verdict else 0,
        clarity=verdict.clarity if verdict else 0,
        turns=c["student_turns"],
        minerva_seconds=c["minerva_seconds"],
        tool_calls=c["tool_calls"],
        tool_failures=c["tool_failures"],
        accepted_results=c["accepted_results"],
        unchecked_formulas=c["unchecked_formulas"],
        contradicted_formulas=c["contradicted_formulas"],
        end_reason=c["end_reason"],
        categories=cats,
        stop_reasons=dict(c["stop_reasons"]),
        closings=dict(c["closings"]),
        cut_reply_chars=list(c["cut_reply_chars"]),
        empty_searches=c["empty_searches"],
        unchecked_symbols=c["unchecked_symbols"],
        dead_end_refusals=c["dead_end_refusals"],
        gave_away_solution=verdict.gave_away_solution if verdict else None,
        student_ownership=verdict.student_ownership if verdict else None,
        tool_support=verdict.tool_support if verdict else None,
        missing_capability=(verdict.missing_capability or "").strip() if verdict else "",
        summary=verdict.summary if verdict else "",
        fix_suggestion=verdict.fix_suggestion if verdict else "",
    )


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (0, 0 when n is 0)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Group:
    n: int
    solved: int
    helped: int
    misled: int
    solve_rate: float
    solve_ci: tuple[float, float]
    help_rate: float
    mean_helpfulness: float
    mean_correctness: float
    mean_turns: float
    median_minerva_seconds: float
    tool_calls_per_session: float
    tool_failure_rate: float  # failed tool calls / tool calls
    categories: dict[str, int]


def group(scores: Sequence[SessionScore]) -> Group:
    n = len(scores)
    solved = sum(s.solved for s in scores)
    helped = sum(s.helped for s in scores)
    calls = sum(s.tool_calls for s in scores)
    cats: Counter[str] = Counter(c for s in scores for c in s.categories)
    judged = [s for s in scores if s.outcome != "unjudged"]

    def mean(values: Iterable[float]) -> float:
        vals = list(values)
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    return Group(
        n=n,
        solved=solved,
        helped=helped,
        misled=sum(s.misled for s in scores),
        solve_rate=round(solved / n, 4) if n else 0.0,
        solve_ci=tuple(round(x, 4) for x in wilson(solved, n)),  # type: ignore[arg-type]
        help_rate=round(helped / n, 4) if n else 0.0,
        mean_helpfulness=mean(s.helpfulness for s in judged),
        mean_correctness=mean(s.correctness for s in judged),
        mean_turns=mean(s.turns for s in scores),
        median_minerva_seconds=round(median([s.minerva_seconds for s in scores]), 2)
        if scores
        else 0.0,
        tool_calls_per_session=round(calls / n, 2) if n else 0.0,
        tool_failure_rate=round(sum(s.tool_failures for s in scores) / calls, 4) if calls else 0.0,
        categories=dict(cats.most_common()),
    )


def summarize(scores: Sequence[SessionScore]) -> dict[str, Any]:
    """Per backend: overall and per subject."""
    by_backend: dict[str, list[SessionScore]] = defaultdict(list)
    for s in scores:
        by_backend[s.backend].append(s)
    out: dict[str, Any] = {}
    for backend, items in sorted(by_backend.items()):
        subjects: dict[str, list[SessionScore]] = defaultdict(list)
        for s in items:
            subjects[s.subject].append(s)
        out[backend] = {
            "overall": asdict(group(items)),
            "subjects": {k: asdict(group(v)) for k, v in sorted(subjects.items())},
        }
    return out


def problem_set_digest(problem_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(problem_ids))).encode()).hexdigest()[:12]


def history_entry(
    run_id: str,
    meta: dict[str, Any],
    scores: Sequence[SessionScore],
) -> list[dict[str, Any]]:
    """One history line per backend of the run (so each model's trend is one series)."""
    lines = []
    summary = summarize(scores)
    for backend, doc in summary.items():
        mine = [s for s in scores if s.backend == backend]
        lines.append(
            {
                "schema": 1,
                "run_id": run_id,
                "backend": backend,
                **{k: v for k, v in meta.items() if k not in {"backends"}},
                "model": meta.get("backends", {}).get(backend, {}),
                "problem_set": problem_set_digest(s.problem_id for s in mine),
                "overall": doc["overall"],
                "subjects": doc["subjects"],
                # Per problem: solved or not, so later runs can be compared on the problems both share.
                "outcomes": {s.problem_id: int(s.solved) for s in mine},
            }
        )
    return lines


def append_history(path: Path, lines: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            doc = json.loads(line)
            if doc.get("schema") == 1:
                out.append(doc)
    return out


@dataclass
class Comparison:
    backend: str
    previous_run: str
    shared: int  # problems both runs attempted
    before: int  # solved before, on the shared problems
    after: int  # solved now, on the shared problems
    gained: int  # solved now, not before
    lost: int  # solved before, not now
    p_value: float  # exact two-sided sign test on the discordant pairs
    verdict: str  # "better", "worse" or "within noise"


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact binomial (McNemar) p-value for discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail: float = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2 * tail)


def compare_runs(current: dict[str, Any], previous: dict[str, Any]) -> Comparison:
    now, then = current.get("outcomes", {}), previous.get("outcomes", {})
    shared = sorted(set(now) & set(then))
    gained = sum(1 for p in shared if now[p] and not then[p])
    lost = sum(1 for p in shared if then[p] and not now[p])
    p = sign_test(gained, lost)
    verdict = "within noise"
    if p < 0.05:
        verdict = "better" if gained > lost else "worse"
    return Comparison(
        backend=str(current.get("backend")),
        previous_run=str(previous.get("run_id")),
        shared=len(shared),
        before=sum(then[p] for p in shared),
        after=sum(now[p] for p in shared),
        gained=gained,
        lost=lost,
        p_value=round(float(p), 4),
        verdict=verdict,
    )


def previous_of(history: Sequence[dict[str, Any]], entry: dict[str, Any]) -> dict[str, Any] | None:
    """The latest earlier run of the same backend that shares at least one problem."""
    earlier = [
        h
        for h in history
        if h.get("backend") == entry.get("backend")
        and h.get("mode", "tutor")
        == entry.get("mode", "tutor")  # assist and tutor runs are not a trend
        and h.get("run_id") != entry.get("run_id")
        and str(h.get("started", "")) < str(entry.get("started", "~"))
        and set(h.get("outcomes", {})) & set(entry.get("outcomes", {}))
    ]
    return earlier[-1] if earlier else None
