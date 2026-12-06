"""The run report: headline numbers, models side by side, trends, and a ranked list of what to fix."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from .metrics import SessionScore, compare_runs, previous_of

# What each failure category usually points at in Minerva, for the fix list.
WHERE_TO_LOOK: dict[str, str] = {
    "minerva_turn_failed": "transport or loop failure: API logs by trace id, `agent/loop.py` stop handling",
    "turn_cut_short": "step, tool-call, time or output limits (`AgentLimits`, `num_predict`): see stop reasons",
    "tool_failure": "tool argument shape and notation (`agent/arguments.py`, `agent/mathinput.py`, recovery)",
    "contradicted_formula_shown": "the model wrote a formula Minerva contradicted: prompt rules, claim checking",
    "no_tool_calls": "routing and prompt: computational questions answered from the model alone",
    "slow_turn": "latency: model size, thinking, tool time (`debug.llm_calls`, `engine_ms`)",
    "judge_failed": "the judge call failed: rerun `report` or check the judge model",
    "misread_problem": "the model misunderstood the student's statement: prompt, context trimming",
    "wrong_math": "wrong results in prose: claim checker coverage, what is marked unchecked",
    "unverified_claims": "important formulas not routed through a tool: prompt rules, routing",
    "no_tool_when_needed": "tool choice: `agent/routing.py`, tool groups loaded for the topic (`toolsets.py`)",
    "irrelevant_computation": "tool choice and argument mapping from the question",
    "refused_in_scope": "over-cautious refusals: prompt wording, `unsupported` statuses that could be answered",
    "over_asking": "asks for what the student already gave: `agent/choice.py`, prompt rules on asking",
    "ignored_question": "reply planning: the model answered a different question",
    "unclear_explanation": "tutoring style in the prompt: steps, plain language",
    "incomplete": "turns that end without an answer: limits, closing summary",
    "repetitive": "repeated calls and replies: recovery policy, history replay",
    "formatting": "LaTeX delimiters, raw JSON in prose (`agent/segments.py`, reasoning stripping)",
}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _ci(ci: Sequence[float]) -> str:
    return f"{100 * ci[0]:.0f}-{100 * ci[1]:.0f}%"


def render(
    meta: dict[str, Any],
    summary: dict[str, Any],
    scores: Sequence[SessionScore],
    history: Sequence[dict[str, Any]],
    entries: Sequence[dict[str, Any]],
    missing: dict[str, str] | None = None,
) -> str:
    lines: list[str] = [f"# Tutor QA run {meta['run_id']}", ""]
    lines += [
        f"Started {meta.get('started', '?')}; Minerva commit `{meta.get('minerva_commit', '?')}`; "
        f"student `{meta.get('student_model')}`, judge `{meta.get('judge_model')}`; seed {meta.get('seed')}; "
        f"up to {meta.get('max_turns')} student messages per session.",
        "",
        "**Solved** means the judge found a complete, correct answer reached with Minerva's help; **helped** "
        "includes partial progress. Intervals are Wilson 95%. Judgments are a cheap model's reading: use them "
        "to find patterns and read the transcripts before acting on one session.",
        "",
    ]
    if missing:
        lines += [
            "Subjects not sampled: " + "; ".join(f"{k} ({v})" for k, v in missing.items()),
            "",
        ]
    if cost := meta.get("cost"):
        lines += [f"Claude usage: {cost}", ""]

    # Models side by side.
    lines += ["## Results by model", ""]
    lines += [
        "| Model | Sessions | Solved | Solve rate (95% CI) | Helped | Misled | Helpfulness | Turns | Median Minerva s/session | Tool calls/session | Tool failure rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for backend, doc in summary.items():
        g = doc["overall"]
        lines.append(
            f"| {backend} | {g['n']} | {g['solved']} | {_pct(g['solve_rate'])} ({_ci(g['solve_ci'])}) | "
            f"{_pct(g['help_rate'])} | {g['misled']} | {g['mean_helpfulness']} | {g['mean_turns']} | "
            f"{g['median_minerva_seconds']} | {g['tool_calls_per_session']} | {_pct(g['tool_failure_rate'])} |"
        )
    lines.append("")
    lines += _model_identities(meta)
    lines += _head_to_head(scores)

    # By subject.
    subjects = sorted({s for doc in summary.values() for s in doc["subjects"]})
    backends = list(summary)
    lines += ["## Solve rate by subject", "", "| Subject | " + " | ".join(backends) + " |"]
    lines.append("|---|" + "---|" * len(backends))
    for subject in subjects:
        cells = []
        for b in backends:
            g = summary[b]["subjects"].get(subject)
            cells.append(f"{g['solved']}/{g['n']} ({_pct(g['solve_rate'])})" if g else "-")
        lines.append(f"| {subject} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += _trends(history, entries)
    lines += _fix_list(scores)
    lines += _sessions(scores)
    return "\n".join(lines).rstrip() + "\n"


def _model_identities(meta: dict[str, Any]) -> list[str]:
    backends = meta.get("backends") or {}
    if not backends:
        return []
    out = ["Models as their host reported them:", ""]
    for label, ident in backends.items():
        bits = [
            f"{k} {ident[k]}"
            for k in ("base_model", "family", "parameter_size", "quantization", "digest", "name")
            if ident.get(k)
        ]
        out.append(f"- **{label}**: " + (", ".join(bits) if bits else "not reported"))
    return [*out, ""]


def _head_to_head(scores: Sequence[SessionScore]) -> list[str]:
    """On problems every model attempted: who solved what."""
    by_problem: dict[str, dict[str, bool]] = defaultdict(dict)
    for s in scores:
        by_problem[s.problem_id][s.backend] = s.solved
    backends = sorted({s.backend for s in scores})
    if len(backends) < 2:
        return []
    shared = [p for p, row in by_problem.items() if len(row) == len(backends)]
    out = [
        "### Head to head on the same problems",
        "",
        f"{len(shared)} problems attempted by every model.",
        "",
    ]
    out += ["| | " + " | ".join(backends) + " |", "|---|" + "---|" * len(backends)]
    for a in backends:
        cells = []
        for b in backends:
            if a == b:
                cells.append("-")
            else:
                cells.append(
                    str(sum(1 for p in shared if by_problem[p][a] and not by_problem[p][b]))
                )
        out.append(f"| **{a}** solved, other did not | " + " | ".join(cells) + " |")
    return [*out, ""]


def _trends(history: Sequence[dict[str, Any]], entries: Sequence[dict[str, Any]]) -> list[str]:
    out = ["## Over time", ""]
    any_rows = False
    for entry in entries:
        series = [h for h in history if h.get("backend") == entry["backend"]][-8:]
        if len(series) < 2:
            continue
        any_rows = True
        out += [f"**{entry['backend']}** (last {len(series)} runs)", ""]
        out += [
            "| Run | Commit | Problem set | Sessions | Solve rate (95% CI) | Helped |",
            "|---|---|---|---|---|---|",
        ]
        for h in series:
            g = h["overall"]
            out.append(
                f"| {h['run_id']} | `{h.get('minerva_commit', '?')}` | `{h.get('problem_set')}` | {g['n']} | "
                f"{_pct(g['solve_rate'])} ({_ci(g['solve_ci'])}) | {_pct(g['help_rate'])} |"
            )
        out.append("")
        prev = previous_of(history, entry)
        if prev is not None:
            c = compare_runs(entry, prev)
            out.append(
                f"Against run {c.previous_run}, on the {c.shared} problems both attempted: solved {c.before} -> "
                f"{c.after} ({c.gained} gained, {c.lost} lost), sign test p = {c.p_value}: **{c.verdict}**."
            )
            out.append("")
    if not any_rows:
        out += [
            "This is the first run in the history for these models; trends appear from the second run.",
            "",
        ]
    out += [
        "To see real progress, rerun the same problems (`--problems-file` with this run's `problems.jsonl`) after "
        "a change: the paired comparison above is then on identical problems.",
        "",
    ]
    return out


def _fix_list(scores: Sequence[SessionScore]) -> list[str]:
    cats: Counter[str] = Counter(c for s in scores for c in s.categories)
    if not cats:
        return ["## What to fix", "", "No failure category was recorded.", ""]
    out = ["## What to fix", "", "Ranked by the number of sessions each category appeared in.", ""]
    for rank, (cat, n) in enumerate(cats.most_common(), start=1):
        hit = [s for s in scores if cat in s.categories]
        unsolved = sum(1 for s in hit if not s.solved)
        out.append(
            f"{rank}. **{cat}**: {n} sessions ({unsolved} unsolved). {WHERE_TO_LOOK.get(cat, '')}"
        )
        suggestions = Counter(s.fix_suggestion.strip() for s in hit if s.fix_suggestion.strip())
        for text, _ in suggestions.most_common(3):
            out.append(f"   - Judge: {text}")
        examples = ", ".join(f"`{s.backend}/{s.problem_id}`" for s in hit[:4])
        out.append(f"   - Sessions: {examples}")
    return [*out, ""]


def _sessions(scores: Sequence[SessionScore]) -> list[str]:
    out = [
        "## Sessions",
        "",
        "| Model | Subject | Problem | Outcome | Turns | Tools (failed) | Categories |",
    ]
    out.append("|---|---|---|---|---|---|---|")
    for s in sorted(scores, key=lambda x: (x.backend, x.subject, x.problem_id)):
        out.append(
            f"| {s.backend} | {s.subject} | `{s.problem_id}` | {s.outcome} | {s.turns} | "
            f"{s.tool_calls} ({s.tool_failures}) | {', '.join(s.categories)} |"
        )
    return [*out, ""]
