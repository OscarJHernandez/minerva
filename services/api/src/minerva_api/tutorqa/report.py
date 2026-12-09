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
        f"up to {meta.get('max_turns')} student messages per session; mode {meta.get('mode', 'tutor')}.",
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
    lines += _turn_limits(scores)
    lines += _formula_marks(scores)
    lines += _assist(scores)
    lines += _missing_capabilities(scores)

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
        settings = ident.get("settings") or {}
        if settings:
            bits.append("run with " + ", ".join(f"{k}={settings[k]}" for k in sorted(settings)))
        out.append(f"- **{label}**: " + (", ".join(bits) if bits else "not reported"))
    return [*out, ""]


def _assist(scores: Sequence[SessionScore]) -> list[str]:
    """Assist mode: did Minerva help the student do the work, or do it for them?"""
    graded = [s for s in scores if s.student_ownership is not None]
    if not graded:
        return []
    by_backend: dict[str, list[SessionScore]] = defaultdict(list)
    for s in graded:
        by_backend[s.backend].append(s)
    out = [
        "## Assisting, not solving",
        "",
        "The student wanted help, not the solution. **Solved by the student** counts sessions solved without "
        "Minerva giving the solution away. Ownership (1 Minerva did the work, 5 the student did it) and tool "
        "support (1 none, 5 the tools checked or computed what each step needed) are the judge's 1-5 scores.",
        "",
        "| Model | Sessions | Solved by the student | Gave the solution away | Ownership | Tool support |",
        "|---|---|---|---|---|---|",
    ]
    for backend, items in sorted(by_backend.items()):
        n = len(items)
        own = sum(1 for s in items if s.solved and not s.gave_away_solution)
        gave = sum(1 for s in items if s.gave_away_solution)
        mean_own = sum(s.student_ownership or 0 for s in items) / n
        support = [s.tool_support for s in items if s.tool_support is not None]
        mean_support = f"{sum(support) / len(support):.2f}" if support else "-"
        out.append(
            f"| {backend} | {n} | {own} ({_pct(own / n)}) | {gave} ({_pct(gave / n)}) | "
            f"{mean_own:.2f} | {mean_support} |"
        )
    return [*out, ""]


def _missing_capabilities(scores: Sequence[SessionScore]) -> list[str]:
    """Assist mode: what the judge says Minerva could not do that the student needed. A list to read, not a
    score: the same gap named in several sessions is a candidate for a new tool or operation."""
    hits = [s for s in scores if s.missing_capability]
    if not hits:
        return []
    out = [
        "## Capabilities the student needed",
        "",
        "What the judge says Minerva could not do that would have helped (an operation no tool offers, an "
        "object or notation a tool refused). Not counted when a tool existed and was not used.",
        "",
        "| Model | Subject | Session | Missing capability |",
        "|---|---|---|---|",
    ]
    for s in sorted(hits, key=lambda x: (x.backend, x.subject, x.problem_id)):
        text = s.missing_capability.replace("|", "/").replace("\n", " ")
        out.append(f"| {s.backend} | {s.subject} | `{s.problem_id}` | {text} |")
    return [*out, ""]


def _turn_limits(scores: Sequence[SessionScore]) -> list[str]:
    """How Minerva's turns ended, per model: a turn cut by a limit hands the student whatever the last call
    wrote, so how it closed and how long that reply was decide whether the session can still be solved."""
    by_backend: dict[str, list[SessionScore]] = defaultdict(list)
    for s in scores:
        by_backend[s.backend].append(s)
    if not any(sum(s.stop_reasons.values()) for s in scores):
        return []
    out = [
        "## Turn limits",
        "",
        "A cut turn stopped at a step, tool-call, time or repeated-call limit. **Closing** is how it ended: "
        "`model_wrap_up` (one last call without tools wrote the reply), `server_summary` (Minerva's fixed "
        "text) or `none`. **Dead ends** are calls refused because the tool kept answering without a new "
        "result.",
        "",
        "| Model | Turns | Cut turns | Stop reasons | Closings | Median reply after a cut (chars) | "
        "Sessions with a cut: solved | Empty handbook searches | Dead-end refusals |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for backend, items in sorted(by_backend.items()):
        stops: Counter[str] = Counter()
        closings: Counter[str] = Counter()
        chars: list[int] = []
        for s in items:
            stops.update(s.stop_reasons)
            closings.update(s.closings)
            chars.extend(s.cut_reply_chars)
        cut_sessions = [s for s in items if s.cut_reply_chars]
        solved_cut = sum(1 for s in cut_sessions if s.solved)
        early = {k: v for k, v in stops.items() if k != "completed"}
        chars.sort()
        median = chars[len(chars) // 2] if chars else "-"
        out.append(
            f"| {backend} | {sum(stops.values())} | {len(chars)} | "
            + (", ".join(f"{k} {v}" for k, v in sorted(early.items())) or "-")
            + " | "
            + (", ".join(f"{k} {v}" for k, v in sorted(closings.items())) or "-")
            + f" | {median} | {solved_cut}/{len(cut_sessions)} | "
            f"{sum(s.empty_searches for s in items)} | {sum(s.dead_end_refusals for s in items)} |"
        )
    return [*out, ""]


def _formula_marks(scores: Sequence[SessionScore]) -> list[str]:
    """Formulas Minerva could not check in the model's prose, claims apart from lone symbols."""
    by_backend: dict[str, list[SessionScore]] = defaultdict(list)
    for s in scores:
        by_backend[s.backend].append(s)
    out = [
        "## Formula checking",
        "",
        "**Unchecked claims** are formulas in a reply that Minerva neither produced nor could test (an "
        "equation, inequality or expression). **Lone symbols** are unchecked marks on a single symbol or "
        "number (`$x$`, `$0$`): they assert nothing and are counted apart. Runs made before this split "
        "counted both together as unchecked, so compare claims only with runs that report symbols.",
        "",
        "| Model | Unchecked claims | Lone symbols | Contradicted |",
        "|---|---|---|---|",
    ]
    for backend, items in sorted(by_backend.items()):
        out.append(
            f"| {backend} | {sum(s.unchecked_formulas for s in items)} | "
            f"{sum(s.unchecked_symbols for s in items)} | {sum(s.contradicted_formulas for s in items)} |"
        )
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
        series = [
            h
            for h in history
            if h.get("backend") == entry["backend"]
            and h.get("mode", "tutor")
            == entry.get("mode", "tutor")  # explore/assist runs are not a trend
            and "solve_rate" in (h.get("overall") or {})
        ][-8:]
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
