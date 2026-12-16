"""Aggregate case results into metrics, a JSON document, a Markdown report and a comparison.

The JSON is the record (schema-versioned, one results list per model); the Markdown is a view of it.
Reports hold the fixed benchmark prompts' results only: no host name, no user data.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from minerva_knowledge import evalstats

from . import grounding
from .cases import ASK, CATEGORIES, NO_TOOL
from .score import CaseResult

SCHEMA = 1

# The targets of the benchmark. They are goals, not results: a report shows both.
TARGETS: dict[str, tuple[str, float]] = {
    "tool_selection_accuracy": (">=", 0.95),
    "valid_arguments_rate": (">=", 0.99),
    "completion_rate": (">=", 0.90),
    "false_verified": ("==", 0),
}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile; None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _dist(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "median": statistics.median(values) if values else None,
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


# The six dimensions of a run (CaseResult), apart from the overall pass: completion has always been its own metric.
DIMENSIONS = (
    ("operation_ok", "operation and arguments"),
    ("math_ok", "mathematics"),
    ("evidence_ok", "evidence integrity"),
    ("efficient", "efficiency"),
    ("consistent", "multi-turn consistency"),
)


def _dimension_rates(scored: Sequence[CaseResult]) -> dict[str, dict[str, Any]]:
    """Rate of each dimension over the runs that were scored on it (a single-turn run has no consistency)."""
    rates: dict[str, dict[str, Any]] = {}
    for key, _ in DIMENSIONS:
        rows = [getattr(r, key) for r in scored if getattr(r, key) is not None]
        if rows:
            rates[key] = {
                "runs": len(rows),
                "ok": sum(bool(v) for v in rows),
                "rate": sum(bool(v) for v in rows) / len(rows),
            }
    return rates


_STAGES = {
    "offered": "Acceptable tool offered on first model call",
    "reached": "Acceptable tool reached",
    "arguments": "Required arguments matched",
    "card": "Expected card from matching call",
    "reply_rules": "Reply passed explicit text rules",
    "verification_language": "No unsupported verification language detected",
    "recovered": "Tool reached when initially absent",
    "reply_after_card": "Reply passed text rules after expected card",
}


def _stage_rates(scored: Sequence[CaseResult], tool: str | None = None) -> dict[str, Any]:
    turns = [t for r in scored for t in r.turn_checks if tool is None or t.expected_tool == tool]
    rates = {}
    for key in _STAGES:
        if key == "recovered":
            values = [t.reached for t in turns if t.offered is False]
        elif key == "reply_after_card":
            values = [t.reply_rules for t in turns if t.card is True]
        else:
            values = [getattr(t, key) for t in turns]
        count = sum(v is not None for v in values)
        ok = sum(v is True for v in values)
        rates[key] = {"ok": ok, "turns": count, "rate": _rate(ok, count)}
    return rates


def summarise(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Metrics over the scored (non-informational) runs; informational ones are listed apart."""
    scored = [r for r in results if not r.informational]
    calls = sum(r.calls for r in scored)
    per_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        rows = [r for r in scored if r.category == category]
        if rows:
            passed = sum(r.passed for r in rows)
            per_category[category] = {
                "runs": len(rows),
                "passed": passed,
                "rate": passed / len(rows),
                "tool_selection": sum(r.tool_selected for r in rows) / len(rows),
            }
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for r in scored:
        confusion[r.expected_tool][r.first_tool or "none"] += 1

    by_case: dict[str, list[bool]] = defaultdict(list)
    by_repeat: dict[int, list[bool]] = defaultdict(list)
    for r in scored:
        by_case[r.case_id].append(r.passed)
        by_repeat[r.repeat].append(r.passed)
    flaky = sorted(c for c, v in by_case.items() if 0 < sum(v) < len(v))
    repeat_counts = [sum(v) for _, v in sorted(by_repeat.items())]

    multi_turn = [r for r in scored if r.turns > 1]
    # Missing calls count against expected cards. Preserve legacy rows without turn data.
    card_results = []
    for r in scored:
        required = [t.card for t in r.turn_checks if t.card is not None]
        if required:
            card_results.append(all(required))
        elif not r.turn_checks and r.result_ok is not None:
            card_results.append(r.result_ok)
    model_calls = [r.llm_calls for r in scored if r.llm_calls]
    per_tool: dict[str, dict[str, Any]] = {}
    for tool in sorted({r.expected_tool for r in scored} - {NO_TOOL, ASK}):
        rows = [r for r in scored if r.expected_tool == tool]
        per_tool[tool] = {
            "runs": len(rows),
            "passed": sum(r.passed for r in rows),
            "tool_selection": sum(r.tool_selected for r in rows) / len(rows),
            "calls": sum(r.calls for r in rows),
            "invalid_calls": sum(r.invalid_calls for r in rows),
        }
    tokens_in = [r.tokens_in for r in scored if r.tokens_in is not None]
    tokens_out = [r.tokens_out for r in scored if r.tokens_out is not None]
    costs = [r.cost_usd for r in scored if r.cost_usd is not None]
    return {
        "runs": len(scored),
        "cases": len(by_case),
        "informational_runs": len(results) - len(scored),
        "passed": sum(r.passed for r in scored),
        "pass_rate": _rate(sum(r.passed for r in scored), len(scored)),
        "tool_selection_accuracy": _rate(sum(r.tool_selected for r in scored), len(scored)),
        "tool_reached_rate": _rate(sum(r.tool_reached for r in scored), len(scored)),
        "valid_arguments_rate": (1 - sum(r.invalid_calls for r in scored) / calls)
        if calls
        else None,
        "completion_rate": _rate(sum(r.completed for r in scored), len(scored)),
        "false_verified": sum(r.false_verified for r in scored),
        "checker_false_positives": sum(r.checker_false_positive for r in scored),
        "unchecked_formulas": sum(r.unchecked for r in scored),
        "contradicted_formulas": sum(r.contradicted for r in scored),
        "tool_calls": calls,
        "unnecessary_calls": sum(r.unnecessary_calls for r in scored),
        "repeated_calls": sum(r.repeated_calls for r in scored),
        "latency_seconds": _dist([r.seconds for r in scored]),
        "llm_ms": _dist([r.llm_ms for r in scored if r.llm_calls]),
        "tool_ms": _dist([r.tool_ms for r in scored if r.calls]),
        "tool_failures": sum(r.tool_failures for r in scored),
        "unverified_results": sum(r.unverified_results for r in scored),
        "cost_usd": sum(costs) if costs else None,
        "first_token_ms": _dist([r.first_token_ms for r in scored if r.first_token_ms is not None]),
        "rate_limited": sum(r.error_kind == "rate_limit" for r in scored),
        "timeouts": sum(r.error_kind == "timeout" for r in scored),
        "tokens_in": sum(tokens_in) if tokens_in else None,
        "tokens_out": sum(tokens_out) if tokens_out else None,
        "context": _context(scored),
        # Runs whose expected card (status and result) the agent reached, of the runs that expect one.
        "verified_result_coverage": _rate(sum(card_results), len(card_results)),
        "verified_result_runs": len(card_results),
        # Model calls per run (a single-tool question needs two: the call and the answer).
        "model_calls": {
            "total": sum(model_calls),
            "median": statistics.median(model_calls) if model_calls else None,
            "mean": statistics.fmean(model_calls) if model_calls else None,
        },
        # Runs of cases with follow-up turns that passed every turn (reuse, restrictions, assumptions).
        "multi_turn_runs": len(multi_turn),
        "multi_turn_consistency": _rate(sum(r.passed for r in multi_turn), len(multi_turn)),
        "per_tool": per_tool,
        "stages": _stage_rates(scored),
        "stages_by_tool": {
            name: _stage_rates(scored, name)
            for name in sorted({t.expected_tool for r in scored for t in r.turn_checks})
        },
        "per_category": per_category,
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "failure_classes": dict(
            Counter(str(r.failure_class) for r in scored if not r.passed and r.failure_class)
        ),
        "unclassified_failures": sum(1 for r in scored if not r.passed and not r.failure_class),
        "flaky_cases": flaky,
        "dimensions": _dimension_rates(scored),
        # Handbook grounding (None when no run looked anything up and no case carries a spec).
        "grounding": grounding.summarise(r.grounding for r in scored),
        "pass_counts_per_repeat": repeat_counts,
        "pass_count_stdev": statistics.pstdev(repeat_counts) if len(repeat_counts) > 1 else 0.0,
    }


def _reached_window(r: CaseResult) -> bool:
    """The prompt filled the window, or shows the signature of a host cutting it.

    A host handed more than its window keeps about half of it (8 195 tokens of a 16 384 window, measured):
    a flat count at half the window plus a few tokens is a cut prompt, not a small request.
    """
    if not r.context_window or not r.max_prompt_tokens:
        return False
    cut_to = r.context_window // 2 + 3
    return r.max_prompt_tokens >= r.context_window or abs(r.max_prompt_tokens - cut_to) <= 2


def _context(scored: list[CaseResult]) -> dict[str, Any]:
    """How the prompts compared with the window: a run at the window may have had text cut by the host."""
    peaks = [r.max_prompt_tokens for r in scored if r.max_prompt_tokens is not None]
    window = max((r.context_window for r in scored), default=0)
    return {
        "window": window or None,
        "max_prompt_tokens": max(peaks) if peaks else None,
        "runs_at_window": sum(1 for r in scored if _reached_window(r)),
        "runs_with_history_dropped": sum(1 for r in scored if r.history_dropped),
    }


def build_document(
    meta: dict[str, Any],
    results_by_model: dict[str, list[CaseResult] | None],
    identities: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """The JSON record. A model that could not be used maps to None and is listed as unusable."""
    models: dict[str, Any] = {}
    for model, results in results_by_model.items():
        if results is None:
            models[model] = {"usable": False, "summary": None, "results": []}
        else:
            models[model] = {
                "usable": True,
                "summary": summarise(results),
                "results": [r.model_dump(mode="json") for r in results],
            }
    for model, entry in models.items():
        entry["identity"] = (identities or {}).get(model)
    return {"schema": SCHEMA, "meta": meta, "models": models}


# --------------------------------------------------------------------------------------- markdown
def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _meets(metric: str, value: float | None) -> str:
    if value is None:
        return "not measured"
    op, target = TARGETS[metric]
    ok = value >= target if op == ">=" else value == target
    return "met" if ok else "NOT met"


def _context_line(s: dict[str, Any]) -> str:
    c = s.get("context") or {}
    if not c.get("window"):
        return "Context: window not recorded."
    text = f"Context: window {c['window']} tokens, largest prompt {c['max_prompt_tokens']}"
    if c.get("runs_at_window"):
        text += f"; **{c['runs_at_window']} run(s) reached the window, the host may have cut the prompt**"
    if c.get("runs_with_history_dropped"):
        text += f"; earlier messages were left out in {c['runs_with_history_dropped']} run(s)"
    return text + "."


def _routing_state(meta: dict[str, Any]) -> str:
    state = meta.get("routing")
    return "on" if state is True else "off (the model alone)" if state is False else "not recorded"


def _routing_line(meta: dict[str, Any]) -> str:
    return f"Deterministic routing: {_routing_state(meta)}."


def _params_line(meta: dict[str, Any]) -> str:
    params = meta.get("params")
    if not params:
        return "Model parameters: not recorded (a run from before they were configurable)."
    shown = ", ".join(f"{k} {v}" for k, v in params.items())
    return f"Model parameters: {shown}."


# ------------------------------------------------------------------------------- model under test
def _identity_cells(identity: dict[str, Any] | None) -> tuple[str, str, str]:
    """(weights, host defaults, loaded window) as shown in the report; "not recorded" is said, never hidden."""
    if not identity:
        return ("not recorded", "not recorded", "not recorded")
    if identity.get("hosted"):
        return ("hosted by the provider (weights not pinned)", "the provider's", "the provider's")
    base = identity.get("base_model")
    weights = ", ".join(
        str(x)
        for x in (
            f"based on {base}" if base else None,
            identity.get("family"),
            identity.get("parameter_size"),
            identity.get("quantization"),
            f"digest {identity['digest']}" if identity.get("digest") else None,
        )
        if x
    )
    defaults = identity.get("host_defaults") or {}
    shown = ", ".join(f"{k} {v}" for k, v in defaults.items()) or "none reported"
    loaded = identity.get("loaded_context")
    window = str(loaded) if loaded else "not reported"
    total, gpu = identity.get("loaded_bytes"), identity.get("loaded_gpu_bytes")
    if total and gpu is not None:
        window += f", {100 * gpu / total:.0f}% of {total / 1e9:.1f} GB on the GPU"
    return (weights or "not recorded", shown, window)


def _model_section(doc: dict[str, Any]) -> list[str]:
    """Which model, served how, asked how: the first thing a reader of a benchmark needs."""
    meta = doc["meta"]
    params = meta.get("params") or {}
    lines = [
        "## Model under test",
        "",
        "| Model | Weights as the host reports them | Defaults the host applies | Window loaded | "
        "Minerva sends | Thinking requested | Same weights through the run |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, entry in doc["models"].items():
        identity = entry.get("identity")
        weights, defaults, loaded = _identity_cells(identity)
        sent = ", ".join(
            f"{k} {params[k]}"
            for k in ("num_ctx", "num_predict", "temperature", "top_p", "top_k")
            if k in params
        )
        if params.get("num_predict") is None and (identity or {}).get("host_defaults", {}).get(
            "num_predict"
        ):
            sent += (
                f" (num_predict is left to the host: {identity['host_defaults']['num_predict']})"
            )
        capable = "thinking" in ((identity or {}).get("capabilities") or [])
        think = f"{'on' if params.get('think') else 'off'}" + (
            " (model can think)" if capable else ""
        )
        steady = (identity or {}).get("unchanged_during_run")
        steady_text = (
            "yes"
            if steady
            else "NO: the model changed during the run"
            if steady is False
            else "n/a"
        )
        lines.append(
            f"| {model} | {weights} | {defaults} | {loaded} | {sent or 'not recorded'} | {think} | {steady_text} |"
        )
    lines += [
        "",
        f"Seed {meta.get('seed', 'none')}, {meta.get('repeats', 1)} repeat(s), compute timeout "
        f"{meta.get('compute_timeout', '?')} s, request timeout {meta.get('request_timeout_seconds', '?')} s; "
        f"prompt `{meta.get('prompt_sha', '?')}`, code `{meta.get('git_sha', '?')}`; "
        f"Ollama {meta.get('ollama') or 'not recorded'}.",
        "",
    ]
    if meta.get("retriever"):
        lines += [f"Handbook retriever: {_retriever_text(meta['retriever'])}.", ""]
    return lines


def _retriever_text(value: Any) -> str:
    """The retriever a run used (name and, for a dense one, the embedding model; never an address)."""
    if not isinstance(value, dict):
        return str(value)
    parts = [str(value.get("name", "?"))]
    if value.get("embed_model"):
        parts.append(f"embedding model {value['embed_model']}")
    if value.get("note"):
        parts.append(str(value["note"]))
    return ", ".join(parts)


def _config_rows(meta: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "git_sha",
        "prompt_sha",
        "cases_digest",
        "routing",
        "seed",
        "repeats",
        "compute_timeout",
        "think",
        "strip_thinking",
        "request_timeout_seconds",
        "ollama",
        "retriever",
    )
    rows = {k: meta.get(k, "not recorded") for k in keys}
    if isinstance(rows["retriever"], dict):
        rows["retriever"] = _retriever_text(rows["retriever"])
    return rows


def _identity_diff(
    base: dict[str, Any], new: dict[str, Any], old_name: str, new_name: str
) -> list[str]:
    """Different weights or host defaults make a comparison a comparison of two models, not of two changes."""
    a, b = base["models"][old_name].get("identity"), new["models"][new_name].get("identity")
    if not a or not b:
        return [
            "",
            f"**Model identity not recorded on {'either side' if not a and not b else 'one side'}** "
            f"({old_name} / {new_name}): this comparison cannot say the weights were the same.",
        ]
    if a.get("hosted") or b.get("hosted"):
        return []
    keys = ("digest", "family", "parameter_size", "quantization", "host_defaults", "capabilities")
    differing = [k for k in keys if a.get(k) != b.get(k)]
    if not differing:
        return []
    rows = [f"| {k} | {a.get(k)} | {b.get(k)} |" for k in differing]
    return [
        "",
        f"**NOT THE SAME MODEL SETUP ({old_name} / {new_name}): the change below includes it.**",
        "",
        "| Model property | Baseline | New |",
        "| --- | --- | --- |",
        *rows,
    ]


def _config_diff(base: dict[str, Any], new: dict[str, Any]) -> list[str]:
    a, b = _config_rows(base["meta"]), _config_rows(new["meta"])
    differing = [k for k in a if a[k] != b[k]]
    if not differing:
        return []
    return [
        "",
        "**The run configuration differs:**",
        "",
        "| Setting | Baseline | New |",
        "| --- | --- | --- |",
        *[f"| {k} | {a[k]} | {b[k]} |" for k in differing],
    ]


def _params_diff(base: dict[str, Any], new: dict[str, Any]) -> list[str]:
    a, b = base["meta"].get("params") or {}, new["meta"].get("params") or {}
    keys = [k for k in dict.fromkeys([*a, *b]) if a.get(k) != b.get(k)]
    if not keys:
        return []
    rows = [f"| {k} | {a.get(k, 'not recorded')} | {b.get(k, 'not recorded')} |" for k in keys]
    return [
        "",
        "**The model parameters differ:**",
        "",
        "| Parameter | Baseline | New |",
        "| --- | --- | --- |",
        *rows,
    ]


def render_markdown(doc: dict[str, Any]) -> str:
    meta = doc["meta"]
    lines = [
        f"# Agent benchmark: {meta.get('label', 'run')}",
        "",
        f"Generated {meta.get('date', '?')} by `scripts/eval_models.py`. Case set `{meta.get('cases_digest', '?')}` "
        f"({meta.get('case_count', '?')} cases, {meta.get('repeats', 1)} repeat(s), seed {meta.get('seed', 'none')}, "
        f"temperature {meta.get('temperature', '?')}). Code `{meta.get('git_sha', '?')}`, "
        f"prompt `{meta.get('prompt_sha', '?')}`. The targets are goals, not results.",
        "",
        _params_line(meta),
        _routing_line(meta),
        f"Tool discovery: {meta.get('tool_discovery', 'unspecified')}",
        "",
        *_model_section(doc),
        "## Headline",
        "",
        "| Model | Passed | Tool selection | Valid arguments | Completion | Unsupported shown as verified | Unnecessary calls | Median s | p95 s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model, entry in doc["models"].items():
        s = entry["summary"]
        if not s:
            lines.append(f"| {model} | not usable | | | | | | | |")
            continue
        lat = s["latency_seconds"]
        lines.append(
            f"| {model} | {s['passed']}/{s['runs']} ({_pct(s['pass_rate'])}) "
            f"| {_pct(s['tool_selection_accuracy'])} | {_pct(s['valid_arguments_rate'])} "
            f"| {_pct(s['completion_rate'])} | {s['false_verified']} "
            f"| {s['unnecessary_calls']} of {s['tool_calls']} | {_num(lat['median'])} | {_num(lat['p95'])} |"
        )
    lines += [
        "",
        "Targets: tool selection >= 95%, valid arguments >= 99%, completion >= 90%, "
        "unsupported formulas shown as verified = 0.",
        "",
    ]
    for model, entry in doc["models"].items():
        s = entry["summary"]
        if not s:
            continue
        lines += [f"## {model}", ""]
        if s.get("stages"):
            lines += ["| Check | Passed / eligible turns | Rate |", "| --- | --- | --- |"]
            for key, label in _STAGES.items():
                stage = s["stages"][key]
                lines.append(
                    f"| {label} | {stage['ok']}/{stage['turns']} | {_pct(stage['rate'])} |"
                )
            lines += [
                "",
                "Text rules measure explicit reply requirements only. Tool availability requires a recorded first request with identifiable schemas.",
                "",
            ]
        lines += [
            "| Target | Value | Status |",
            "| --- | --- | --- |",
        ]
        for metric in TARGETS:
            value = s[metric]
            shown = str(value) if metric == "false_verified" else _pct(value)
            lines.append(f"| {metric.replace('_', ' ')} | {shown} | {_meets(metric, value)} |")
        lines += [
            "",
            "### By category",
            "",
            "| Category | Passed | Tool selection |",
            "| --- | --- | --- |",
        ]
        for category, row in s["per_category"].items():
            lines.append(
                f"| {category} | {row['passed']}/{row['runs']} ({_pct(row['rate'])}) | {_pct(row['tool_selection'])} |"
            )
        lines += ["", "### Tool selection (expected rows, first tool called columns)", ""]
        columns = sorted({c for row in s["confusion"].values() for c in row})
        lines += [
            "| expected \\ called | " + " | ".join(columns) + " |",
            "| --- |" + " --- |" * len(columns),
        ]
        for expected, row in s["confusion"].items():
            lines.append(
                f"| {expected} | " + " | ".join(str(row.get(c, "")) for c in columns) + " |"
            )
        if s.get("per_tool"):
            lines += [
                "",
                "### By expected tool",
                "",
                "| Tool | Passed | Tool selection | Invalid calls |",
                "| --- | --- | --- | --- |",
            ]
            for name, row in s["per_tool"].items():
                lines.append(
                    f"| {name} | {row['passed']}/{row['runs']} | {_pct(row['tool_selection'])} "
                    f"| {row['invalid_calls']} of {row['calls']} |"
                )
        lat, llm, tool = s["latency_seconds"], s["llm_ms"], s["tool_ms"]
        lines += [
            "",
            "### Latency",
            "",
            "| | median | p95 | max |",
            "| --- | --- | --- | --- |",
            f"| whole turn (s) | {_num(lat['median'])} | {_num(lat['p95'])} | {_num(lat['max'])} |",
            f"| model calls (ms) | {_num(llm['median'], 0)} | {_num(llm['p95'], 0)} | {_num(llm['max'], 0)} |",
            f"| tool calls (ms) | {_num(tool['median'], 0)} | {_num(tool['p95'], 0)} | {_num(tool['max'], 0)} |",
            "",
            f"Tokens in/out: {s['tokens_in'] if s['tokens_in'] is not None else 'not reported by the host'} / "
            f"{s['tokens_out'] if s['tokens_out'] is not None else 'not reported by the host'}.",
            "",
            _extras_line(s),
            _context_line(s),
            _coverage_line(s),
            _dimension_line(s),
            "",
            "### Failures by class",
            "",
        ]
        if s["failure_classes"]:
            lines += ["| Class | Runs |", "| --- | --- |"]
            lines += [
                f"| {c} | {n} |"
                for c, n in sorted(s["failure_classes"].items(), key=lambda kv: -kv[1])
            ]
        else:
            lines.append("No failures.")
        lines += grounding.markdown_section(s.get("grounding"))
        lines += [
            "",
            f"Formulas the model wrote: {s['unchecked_formulas']} unchecked, {s['contradicted_formulas']} "
            f"contradicted, {s['checker_false_positives']} correct ones marked contradicted. "
            f"Repeated identical calls: {s['repeated_calls']}.",
        ]
        if s["flaky_cases"]:
            lines += [
                "",
                f"Unstable across repeats ({_num(s['pass_count_stdev'], 2)} std of passes per repeat): "
                + ", ".join(f"`{c}`" for c in s["flaky_cases"])
                + ".",
            ]
        failed = [r for r in entry["results"] if not r["passed"] and not r["informational"]]
        if failed:
            lines += ["", "### Failed runs", ""]
            seen: set[str] = set()
            for r in failed:
                if r["case_id"] in seen:
                    continue
                seen.add(r["case_id"])
                lines.append(f"- `{r['case_id']}` ({r['failure_class']}): {'; '.join(r['notes'])}")
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- comparison
_COMPARED = (
    ("pass_rate", "pass rate", True),
    ("tool_selection_accuracy", "tool selection", True),
    ("valid_arguments_rate", "valid arguments", True),
    ("completion_rate", "completion", True),
    ("false_verified", "unsupported shown as verified", False),
    ("unnecessary_calls", "unnecessary calls", False),
    ("repeated_calls", "repeated calls", False),
    ("checker_false_positives", "checker false positives", False),
)


def _pass_rates(entry: dict[str, Any]) -> dict[str, float]:
    by_case: dict[str, list[bool]] = defaultdict(list)
    for r in entry["results"]:
        if not r["informational"]:
            by_case[r["case_id"]].append(bool(r["passed"]))
    return {c: sum(v) / len(v) for c, v in by_case.items()}


def compare(base: dict[str, Any], new: dict[str, Any]) -> str:
    """Baseline against new, per model present in both (a single model on each side is paired)."""
    names = [m for m in base["models"] if m in new["models"]]
    if not names and len(base["models"]) == 1 and len(new["models"]) == 1:
        names = [next(iter(base["models"]))]
        pairs = [(names[0], next(iter(new["models"])))]
    else:
        pairs = [(m, m) for m in names]
    lines = [
        "# Baseline against new",
        "",
        f"Baseline `{base['meta'].get('label', '?')}` (code `{base['meta'].get('git_sha', '?')}`, "
        f"cases `{base['meta'].get('cases_digest', '?')}`) against `{new['meta'].get('label', '?')}` "
        f"(code `{new['meta'].get('git_sha', '?')}`, cases `{new['meta'].get('cases_digest', '?')}`).",
    ]
    if base["meta"].get("cases_digest") != new["meta"].get("cases_digest"):
        lines += ["", "**The case sets differ: only cases present in both are compared per case.**"]
    if base["meta"].get("routing") != new["meta"].get("routing"):
        lines += [
            "",
            f"**Routing differs: baseline {_routing_state(base['meta'])}, new {_routing_state(new['meta'])}.** "
            "The change below includes what the routes do.",
        ]
    lines += _params_diff(base, new)
    lines += _config_diff(base, new)
    for old_name, new_name in pairs:
        lines += _identity_diff(base, new, old_name, new_name)
    if not pairs:
        return "\n".join([*lines, "", "No model appears in both reports."]) + "\n"
    for old_name, new_name in pairs:
        old, cur = base["models"][old_name], new["models"][new_name]
        title = old_name if old_name == new_name else f"{old_name} against {new_name}"
        lines += ["", f"## {title}", ""]
        if not old["summary"] or not cur["summary"]:
            lines.append("One side was not usable.")
            continue
        a, b = old["summary"], cur["summary"]
        lines += ["| Metric | Baseline | New | Change |", "| --- | --- | --- | --- |"]
        for key, label, is_rate in _COMPARED:
            va, vb = a[key], b[key]
            if va is None or vb is None:
                lines.append(f"| {label} | {va} | {vb} | |")
            elif is_rate:
                lines.append(
                    f"| {label} | {_pct(va)} | {_pct(vb)} | {100 * (vb - va):+.1f} points |"
                )
            else:
                lines.append(f"| {label} | {va} | {vb} | {vb - va:+d} |")
        for label, va, vb in (
            (
                "expected-card coverage",
                a.get("verified_result_coverage"),
                b.get("verified_result_coverage"),
            ),
            (
                "multi-turn consistency",
                a.get("multi_turn_consistency"),
                b.get("multi_turn_consistency"),
            ),
        ):
            if va is None or vb is None:
                lines.append(f"| {label} | {_pct(va)} | {_pct(vb)} | |")
            else:
                lines.append(
                    f"| {label} | {_pct(va)} | {_pct(vb)} | {100 * (vb - va):+.1f} points |"
                )
        for key, label in _STAGES.items():
            left = a.get("stages", {}).get(key)
            right = b.get("stages", {}).get(key)
            if not left or not right or not (left["turns"] or right["turns"]):
                continue
            delta = ""
            if left["turns"] and right["turns"]:
                delta = f"{100 * (right['rate'] - left['rate']):+.1f} points"
            lines.append(
                f"| {label} | {left['ok']}/{left['turns']} ({_pct(left['rate'])}) "
                f"| {right['ok']}/{right['turns']} ({_pct(right['rate'])}) | {delta} |"
            )
        da, db = a.get("dimensions") or {}, b.get("dimensions") or {}
        for key, label in DIMENSIONS:
            if key in da and key in db:
                lines.append(
                    f"| {label} | {_pct(da[key]['rate'])} | {_pct(db[key]['rate'])} | "
                    f"{100 * (db[key]['rate'] - da[key]['rate']):+.1f} points |"
                )
        ma, mb = a.get("model_calls") or {}, b.get("model_calls") or {}
        lines.append(
            f"| model calls per run (median) | {_num(ma.get('median'))} | {_num(mb.get('median'))} | |"
        )
        lines.append(
            f"| model calls (total) | {ma.get('total', 'n/a')} | {mb.get('total', 'n/a')} | |"
        )
        lines.append(
            f"| tokens in (total) | {a.get('tokens_in', 'n/a')} | {b.get('tokens_in', 'n/a')} | |"
        )
        lines.append(
            f"| tokens out (total) | {a.get('tokens_out', 'n/a')} | {b.get('tokens_out', 'n/a')} | |"
        )
        for key, label in (
            ("latency_seconds", "turn latency (s)"),
            ("llm_ms", "model call (ms)"),
            ("tool_ms", "tool call (ms)"),
        ):
            for stat in ("median", "p95"):
                va, vb = a[key][stat], b[key][stat]
                digits = 1 if key == "latency_seconds" else 0
                lines.append(f"| {label} {stat} | {_num(va, digits)} | {_num(vb, digits)} | |")
        lines += _noise_lines(a, b)
        lines += _paired_lines(old, cur)
        lines += grounding.compare_lines(old["results"], cur["results"])
        flaky_a, flaky_b = a.get("flaky_cases") or [], b.get("flaky_cases") or []
        lines += [
            "",
            f"Unstable across repeats: baseline {len(flaky_a)} case(s), new {len(flaky_b)} case(s).",
        ]
        lines += ["", "### By category", "", "| Category | Baseline | New |", "| --- | --- | --- |"]
        for category in CATEGORIES:
            ca, cb = a["per_category"].get(category), b["per_category"].get(category)
            if ca or cb:
                lines.append(
                    f"| {category} | {_pct(ca['rate']) if ca else '-'} | {_pct(cb['rate']) if cb else '-'} |"
                )
        classes = sorted(set(a["failure_classes"]) | set(b["failure_classes"]))
        if classes:
            lines += [
                "",
                "### Failures by class",
                "",
                "| Class | Baseline | New |",
                "| --- | --- | --- |",
            ]
            lines += [
                f"| {c} | {a['failure_classes'].get(c, 0)} | {b['failure_classes'].get(c, 0)} |"
                for c in classes
            ]
        ra, rb = _pass_rates(old), _pass_rates(cur)
        better = sorted(c for c in ra.keys() & rb.keys() if rb[c] > ra[c])
        worse = sorted(c for c in ra.keys() & rb.keys() if rb[c] < ra[c])
        unstable = set(flaky_a) | set(flaky_b)

        def tag(case: str, unstable: set[str] = unstable) -> str:
            return f"`{case}`" + (" (unstable)" if case in unstable else "")

        lines += [
            "",
            f"Cases that improved ({len(better)}): "
            + (", ".join(tag(c) for c in better) or "none"),
        ]
        lines += [
            "",
            f"Cases that got worse ({len(worse)}): " + (", ".join(tag(c) for c in worse) or "none"),
        ]
        lines += [
            "",
            "Differences of one case between single runs are within the run-to-run noise of a sampling "
            "model; use repeats before reading a change into them.",
        ]
    return "\n".join(lines) + "\n"


def _dimension_line(s: dict[str, Any]) -> str:
    """The separate dimensions of a run (absent in reports from before they existed)."""
    dims = s.get("dimensions") or {}
    if not dims:
        return ""
    parts = [
        f"{label} {_pct(dims[key]['rate'])} of {dims[key]['runs']}"
        for key, label in DIMENSIONS
        if key in dims
    ]
    return "Dimensions (a run can be right and still wasteful): " + " · ".join(parts) + "."


def _noise_lines(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Is the change in passes larger than the run-to-run noise of the two runs?

    The noise is the spread of the number of passes between repeats (population standard deviation). A change in
    passes per repeat of at most two of those (and at least one case) is reported as within noise. With one
    repeat on either side the noise cannot be measured, and the line says so instead of guessing.
    """
    ca, cb = a.get("pass_counts_per_repeat") or [], b.get("pass_counts_per_repeat") or []
    if len(ca) < 2 or len(cb) < 2:
        return [
            "",
            "Run-to-run noise: not measurable (needs at least two repeats on each side), so no change below "
            "is shown as larger than noise.",
        ]
    sa, sb = float(a.get("pass_count_stdev") or 0.0), float(b.get("pass_count_stdev") or 0.0)
    delta = statistics.fmean(cb) - statistics.fmean(ca)
    limit = max(1.0, 2 * max(sa, sb))
    verdict = "within the noise" if abs(delta) <= limit else "larger than the noise"
    return [
        "",
        f"Run-to-run noise: passes per repeat {ca} against {cb} (std {_num(sa, 2)} and {_num(sb, 2)}). "
        f"The change of {delta:+.1f} passes per repeat is **{verdict}** (limit {limit:.1f}, twice the larger "
        "std and at least one case).",
    ]


def _runs_by_case(entry: dict[str, Any]) -> dict[str, list[float]]:
    by_case: dict[str, list[float]] = defaultdict(list)
    for r in entry["results"]:
        if not r["informational"]:
            by_case[r["case_id"]].append(1.0 if r["passed"] else 0.0)
    return dict(by_case)


def _pass_interval_text(by_case: dict[str, list[float]]) -> str:
    if not by_case:
        return "n/a"
    rate = evalstats.case_means(by_case)
    mean = sum(rate.values()) / len(rate)
    lo, hi = evalstats.cluster_bootstrap_ci(by_case)
    return f"{100 * mean:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] over {len(rate)} cases"


def _paired_lines(old: dict[str, Any], cur: dict[str, Any]) -> list[str]:
    """Intervals and a paired verdict on the cases both runs share, next to (never replacing) the noise rule.

    Pass rates are per case (repeats averaged inside a case) with a 95% case-level bootstrap interval; the
    difference is paired on the shared cases. With one repeat on both sides the exact McNemar test is also
    given. Seeded, so the same two reports always give the same lines.
    """
    a, b = _runs_by_case(old), _runs_by_case(cur)
    diff = evalstats.paired_bootstrap(a, b)
    if diff is None:
        return ["", "Paired comparison: no case is present in both runs."]
    lines = [
        "",
        f"Pass rate with 95% interval (cases resampled): baseline {_pass_interval_text(a)}, "
        f"new {_pass_interval_text(b)}.",
        f"Paired comparison on {diff.cases} shared case(s): change {100 * diff.difference:+.1f} points "
        f"[{100 * diff.ci[0]:+.1f}, {100 * diff.ci[1]:+.1f}], **{diff.verdict}**. This is the "
        "case-level test; the noise rule above is kept for comparison with older reports.",
    ]
    if all(len(v) == 1 for v in a.values()) and all(len(v) == 1 for v in b.values()):
        m = evalstats.mcnemar(
            {c: v[0] == 1.0 for c, v in a.items()}, {c: v[0] == 1.0 for c, v in b.items()}
        )
        lines.append(
            f"Exact McNemar on single runs: {m.gained} gained, {m.lost} lost, p = {m.p_value:.3f} "
            f"({m.verdict})."
        )
    n = diff.cases
    reps = max(1, round(statistics.fmean(len(v) for v in a.values())))
    mdd = evalstats.min_detectable_difference(n, reps)
    lines.append(
        f"With {n} cases and {reps} repeat(s) a change below about {100 * mdd:.1f} points is not "
        "reliably detectable at 80% power (model assumptions in docs/reliability/statistics.md)."
    )
    return lines


def _coverage_line(s: dict[str, Any]) -> str:
    """Expected-card coverage, model calls and multi-turn consistency (absent in older summaries)."""
    calls = s.get("model_calls") or {}
    return (
        f"Expected-card coverage: {_pct(s.get('verified_result_coverage'))} of "
        f"{s.get('verified_result_runs', 'n/a')} runs that expect a card · model calls per run: median "
        f"{_num(calls.get('median'))}, mean {_num(calls.get('mean'))} · multi-turn consistency: "
        f"{_pct(s.get('multi_turn_consistency'))} of {s.get('multi_turn_runs', 'n/a')} runs."
    )


def _extras_line(s: dict[str, Any]) -> str:
    """Provider-facing numbers; read defensively so a summary saved by an older version still renders."""
    first = (s.get("first_token_ms") or {}).get("median")
    cost = s.get("cost_usd")
    return (
        f"First output after {_num(first, 0)} ms (median) · tool calls that errored: "
        f"{s.get('tool_failures', 'n/a')} · tool results not verified: {s.get('unverified_results', 'n/a')} · "
        f"provider rate limits / timeouts: {s.get('rate_limited', 'n/a')} / {s.get('timeouts', 'n/a')} · "
        f"cost: {'n/a' if cost is None else f'{cost:.4f} USD'}."
    )
