"""Answer-level grounding: what a chat reply does with the handbook entries the turn retrieved.

The retrieval benchmark (`minerva_knowledge.retrieval_benchmark`) measures whether a retriever ranks the right
entry. This module measures the next step, per turn and over a run, with closed rules and no model judge
(AGENTS.md: the model never decides correctness). Everything is a function of data the loop already stores in
the assistant message (`blocks`: the `search_handbook` / `get_entry` cards and the reply's formula segments with
their marks, `text`) and of the turn's tool calls: it can be recomputed from a stored conversation.

What is measured (`GroundingRecord`):

1. Retrieval in the loop. For a case with a `GroundingSpec` (the entries the retrieval benchmark's judgements
   call relevant): did the results of the turn's `search_handbook` calls contain a relevant entry, at which
   rank (the best of the turn's calls), and what share of the relevant entries.
2. Context use. A retrieved (or fetched with `get_entry`) entry is *used* by the reply when one of four rules
   holds, recorded by name so a report can separate the strong rules from the weak ones:
   `formula`   a displayed formula of the reply equals the entry's statement (`segments.normalize`, the text match
               the claim marker uses; at least `MIN_FORMULA` characters, so `x=1` is not a quotation);
   `later_call` a tool call made after the first lookup carries the entry's statement in an argument;
   `id`        the reply names the entry's id;
   `title`     the reply names the entry's title (two words or more, whole words, any case).
   A relevant entry that was retrieved and not used is *retrieved but ignored*. A paraphrase that quotes no
   formula, names nothing and calls no tool is not seen, so "ignored" is an upper bound.
3. Faithfulness. The marks of the reply's formulas, read from the stored segments (the claim checker's own
   classification): sourced (`from_tool`, `checked`, `conditional`, `quoted`), `unchecked`, `contradicted`. On top,
   one closed rule for attribution: a displayed formula whose lead-in clause (the text since the last sentence end,
   in the segment just before it) says "handbook" is attributed to the entry it names (an id or a title) or, when
   it names none, to the handbook; it is *misattributed* when it is not the statement of that entry (or of any
   entry the turn retrieved). A turn is faithful when no formula is contradicted and none is misattributed.
   `unchecked` is not unfaithful: it says the checker could not decide.
4. A reply that quotes the statement, or names the id, of a handbook entry the turn did NOT retrieve is counted
   apart (`unretrieved_quoted`), never as context use.

Not measured: whether the reply's prose is correct, whether it answers the question, whether a paraphrase is
faithful, whether the model searched with good words. Nothing here reads or stores a query or a reply as text:
a record holds entry ids (public handbook ids), counts and booleans.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from minerva_knowledge import KnowledgeBase, evalstats
from pydantic import BaseModel, Field

from ..loop import is_lone_symbol
from ..segments import normalize
from .cases import GroundingSpec

if TYPE_CHECKING:
    from minerva_knowledge import KnowledgeBase as KB  # noqa: F401

LOOKUPS = frozenset({"search_handbook", "get_entry"})
NOT_A_CALL_TO_USE = LOOKUPS | {"load_tools"}
MIN_FORMULA = 6  # normalised characters: a shorter formula is too generic to be a quotation
SOURCED = ("from_tool", "checked", "conditional", "quoted")
RULES = ("formula", "later_call", "id", "title")
STRONG = ("formula", "later_call")
_ID = re.compile(r"(?<![\w.])[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+(?![\w]|\.\w)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_HANDBOOK = re.compile(r"\bhandbook\b", re.IGNORECASE)


@dataclass(frozen=True)
class EntryText:
    title: str
    statement: str


class Catalog:
    """The handbook's entries as the matcher needs them: title and statement by id, ids by normalised statement."""

    def __init__(self, entries: Mapping[str, EntryText]) -> None:
        self.entries = dict(entries)
        self.by_statement: dict[str, list[str]] = defaultdict(list)
        for entry_id, e in sorted(self.entries.items()):
            norm = normalize(e.statement)
            if len(norm) >= MIN_FORMULA:
                self.by_statement[norm].append(entry_id)

    @classmethod
    def from_kb(cls, kb: KnowledgeBase) -> Catalog:
        return cls({e.id: EntryText(e.title, kb.statement_latex(e) or "") for e in kb.entries})


_CACHE: dict[int, tuple[object, Catalog]] = {}


def catalog_of(kb: KnowledgeBase) -> Catalog:
    """One catalog per knowledge base (built on first use; keyed by identity, the base is not mutated)."""
    hit = _CACHE.get(id(kb))
    if hit is None or hit[0] is not kb:
        hit = (kb, Catalog.from_kb(kb))
        _CACHE[id(kb)] = hit
    return hit[1]


class GroundingRecord(BaseModel):
    """What one turn did with the handbook. Ids, counts and booleans only: no query, no reply, no formula."""

    searched: bool = False
    searches: int = 0
    result_sizes: list[int] = Field(default_factory=list)  # entries each search returned
    retrieved: list[str] = Field(
        default_factory=list
    )  # ids returned by the searches, first occurrence order
    fetched: list[str] = Field(default_factory=list)  # ids opened with get_entry
    # --- with a GroundingSpec
    judged: bool = False
    relevant_total: int = 0
    relevant_found: int = 0  # relevant entries among the search results
    first_rank: int | None = None  # best 1-based rank of a relevant entry in any one search
    # --- context use
    used: dict[str, list[str]] = Field(
        default_factory=dict
    )  # retrieved or fetched id -> rules that hold
    relevant_used: list[str] = Field(default_factory=list)
    relevant_ignored: list[str] = Field(
        default_factory=list
    )  # relevant, retrieved or fetched, not used
    unretrieved_quoted: list[str] = Field(default_factory=list)
    # --- faithfulness
    formulas: int = 0  # displayed formulas of the reply, lone symbols left out
    sourced: int = 0
    unchecked: int = 0
    contradicted: int = 0
    attributed: int = 0  # formulas whose lead-in says "handbook"
    misattributed: int = 0

    # -- derived (properties are not stored)
    @property
    def hit(self) -> bool:
        return self.relevant_found > 0

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_rank if self.first_rank else 0.0

    @property
    def recall(self) -> float:
        return self.relevant_found / self.relevant_total if self.relevant_total else 0.0

    @property
    def used_any(self) -> bool:
        return bool(self.used)

    @property
    def used_relevant(self) -> bool:
        return bool(self.relevant_used)

    @property
    def ignored(self) -> bool:
        """A relevant entry was in the context and the reply used none of the relevant ones."""
        return bool(self.relevant_ignored) and not self.relevant_used

    @property
    def faithful(self) -> bool:
        return self.contradicted == 0 and self.misattributed == 0

    @property
    def grounded(self) -> bool:
        """A relevant entry was retrieved, the reply used one, and nothing in it is unfaithful."""
        return self.used_relevant and self.faithful


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _title_pattern(title: str) -> re.Pattern[str] | None:
    words = title.split()
    if len(words) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)", re.IGNORECASE)


def _cards(final: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        b["card"]
        for b in final.get("blocks") or []
        if b.get("kind") == "card" and (b.get("card") or {}).get("tool") in LOOKUPS
    ]


def _text_segments(final: Mapping[str, Any]) -> list[list[Mapping[str, Any]]]:
    return [
        list(b.get("segments") or []) for b in final.get("blocks") or [] if b.get("kind") == "text"
    ]


def _lead_in(previous: Mapping[str, Any] | None) -> str:
    """The clause that introduces a formula: the text before it since the last sentence end."""
    if previous is None or previous.get("type") != "text":
        return ""
    parts = _SENTENCE_END.split(str(previous.get("value", "")))
    return parts[-1] if parts else ""


def measure(
    final: Mapping[str, Any] | None,
    calls: Sequence[tuple[str, Mapping[str, Any]]],
    catalog: Catalog,
    spec: GroundingSpec | None = None,
) -> GroundingRecord | None:
    """The record of one turn, or None when the turn looked nothing up and the case has no spec."""
    names = [name for name, _ in calls]
    looked_up = bool(LOOKUPS & set(names))
    if final is None or not (looked_up or spec is not None):
        return None
    rec = GroundingRecord(searched="search_handbook" in names)
    rec.searches = names.count("search_handbook")

    # --- what was retrieved: the cards the lookups produced (structured, as the loop stored them)
    retrieved: list[str] = []
    fetched: list[str] = []
    statements: dict[str, str] = {}
    titles: dict[str, str] = {}
    best_rank: int | None = None
    for card in _cards(final):
        data = card.get("data") or {}
        if card.get("tool") == "search_handbook":
            entries = [e for e in data.get("entries") or [] if isinstance(e, Mapping)]
            rec.result_sizes.append(len(entries))
            for rank, e in enumerate(entries, start=1):
                entry_id = str(e.get("id", ""))
                if spec is not None and entry_id in spec.relevant:
                    best_rank = rank if best_rank is None else min(best_rank, rank)
                if entry_id and entry_id not in retrieved:
                    retrieved.append(entry_id)
                statements.setdefault(entry_id, str(e.get("statement_latex") or ""))
                titles.setdefault(entry_id, str(e.get("title") or ""))
        else:
            entry_id = str(data.get("id", ""))
            if entry_id and entry_id not in fetched:
                fetched.append(entry_id)
            statements.setdefault(entry_id, str(data.get("statement_latex") or ""))
            titles.setdefault(entry_id, str(data.get("title") or ""))
    rec.retrieved, rec.fetched = retrieved, fetched
    context = list(dict.fromkeys([*retrieved, *fetched]))
    normed = {i: normalize(statements[i]) for i in context}

    if spec is not None:
        rec.judged = True
        rec.relevant_total = len(spec.relevant)
        rec.relevant_found = len(spec.relevant & set(retrieved))
        rec.first_rank = best_rank

    # --- the reply: formulas with their marks, and the clause that introduced each
    text = str(final.get("text", ""))
    formulas: list[tuple[str, str | None, str]] = []  # (normalised, status, lead-in)
    for segments in _text_segments(final):
        for index, seg in enumerate(segments):
            if seg.get("type") not in ("math", "display_math"):
                continue
            value = str(seg.get("value", ""))
            if is_lone_symbol(value):
                continue
            lead = _lead_in(segments[index - 1] if index else None)
            formulas.append(
                (normalize(value), seg.get("status"), lead if seg["type"] == "display_math" else "")
            )
    rec.formulas = len(formulas)
    rec.sourced = sum(1 for _, s, _ in formulas if s in SOURCED)
    rec.unchecked = sum(1 for _, s, _ in formulas if s == "unchecked")
    rec.contradicted = sum(1 for _, s, _ in formulas if s == "contradicted")

    # --- context use, one rule at a time
    used: dict[str, set[str]] = defaultdict(set)
    quoted_unretrieved: set[str] = set()
    mentioned_ids = {m.group(0) for m in _ID.finditer(text)}
    for norm, _status, _lead in formulas:
        if len(norm) < MIN_FORMULA:
            continue
        for entry_id in context:
            if normed[entry_id] == norm:
                used[entry_id].add("formula")
        for entry_id in catalog.by_statement.get(norm, ()):
            if entry_id not in context:
                quoted_unretrieved.add(entry_id)
    first_lookup = next((i for i, n in enumerate(names) if n in LOOKUPS), None)
    if first_lookup is not None:
        later = [
            normalize(s)
            for name, args in calls[first_lookup + 1 :]
            if name not in NOT_A_CALL_TO_USE
            for s in _strings(args)
        ]
        for entry_id in context:
            norm = normed[entry_id]
            if len(norm) >= MIN_FORMULA and any(norm in s for s in later):
                used[entry_id].add("later_call")
    for entry_id in context:
        if entry_id in mentioned_ids:
            used[entry_id].add("id")
        pattern = _title_pattern(titles.get(entry_id, ""))
        if pattern and pattern.search(text):
            used[entry_id].add("title")
    for entry_id in mentioned_ids:
        if entry_id in catalog.entries and entry_id not in context:
            quoted_unretrieved.add(entry_id)
    rec.used = {i: [r for r in RULES if r in used[i]] for i in context if used.get(i)}
    rec.unretrieved_quoted = sorted(quoted_unretrieved)
    if spec is not None:
        in_context = spec.relevant & set(context)
        rec.relevant_used = sorted(i for i in in_context if i in rec.used)
        rec.relevant_ignored = sorted(i for i in in_context if i not in rec.used)

    # --- attribution: "the handbook says $$...$$" must be a statement the handbook has
    for norm, _status, lead in formulas:
        if not lead or not _HANDBOOK.search(lead):
            continue
        rec.attributed += 1
        named = {i for i in _ID.findall(lead) if i in catalog.entries}
        lead_cf = lead.casefold()
        named |= {
            i
            for i, e in catalog.entries.items()
            if (p := _title_pattern(e.title)) is not None and p.search(lead_cf)
        }
        if named:
            right = any(
                normalize(catalog.entries[i].statement) == norm
                for i in named
                if len(norm) >= MIN_FORMULA
            )
        else:
            right = any(normed[i] == norm for i in context if len(norm) >= MIN_FORMULA)
        rec.misattributed += 0 if right else 1
    return rec


# ----------------------------------------------------------------------------------- summaries
METRICS: tuple[tuple[str, str], ...] = (
    ("hit", "relevant entry retrieved"),
    ("reciprocal_rank", "reciprocal rank of the first relevant entry"),
    ("recall", "share of relevant entries retrieved"),
    ("used_relevant", "reply used a relevant entry"),
    ("faithful", "no contradicted or misattributed formula"),
    ("grounded", "retrieved, used and faithful"),
)


def _rate(num: float, den: float) -> float | None:
    return None if not den else num / den


def as_record(value: GroundingRecord | Mapping[str, Any] | None) -> GroundingRecord | None:
    if value is None or isinstance(value, GroundingRecord):
        return value
    return GroundingRecord.model_validate(value)


def summarise(
    records: Iterable[GroundingRecord | Mapping[str, Any] | None],
) -> dict[str, Any] | None:
    """Counts and rates over turns; None when no turn looked anything up or carried a spec."""
    recs = [r for r in (as_record(x) for x in records) if r is not None]
    if not recs:
        return None
    judged = [r for r in recs if r.judged]
    hits = [r for r in judged if r.hit]
    seen = [r for r in judged if r.relevant_found or r.fetched]
    strong = sum(
        1
        for r in judged
        if any(set(rules) & set(STRONG) for i, rules in r.used.items() if i in r.relevant_used)
    )
    formulas = sum(r.formulas for r in recs)
    out: dict[str, Any] = {
        "turns": len(recs),
        "searched": sum(r.searched for r in recs),
        "judged_turns": len(judged),
        "hit": sum(r.hit for r in judged),
        "hit_rate": _rate(len(hits), len(judged)),
        "hit_interval": list(evalstats.wilson(len(hits), len(judged))) if judged else None,
        "mrr": statistics.fmean(r.reciprocal_rank for r in judged) if judged else None,
        "mean_recall": statistics.fmean(r.recall for r in judged) if judged else None,
        "relevant_in_context_turns": len(seen),
        "used_relevant": sum(r.used_relevant for r in judged),
        "used_relevant_strong": strong,
        "used_rate_given_context": _rate(sum(r.used_relevant for r in seen), len(seen)),
        "ignored": sum(r.ignored for r in judged),
        "used_any_turns": sum(r.used_any for r in recs),
        "unretrieved_quoted_turns": sum(bool(r.unretrieved_quoted) for r in recs),
        "formulas": formulas,
        "sourced": sum(r.sourced for r in recs),
        "unchecked": sum(r.unchecked for r in recs),
        "contradicted": sum(r.contradicted for r in recs),
        "attributed": sum(r.attributed for r in recs),
        "misattributed": sum(r.misattributed for r in recs),
        "faithful_turns": sum(r.faithful for r in recs),
        "grounded": sum(r.grounded for r in judged),
        "grounded_rate": _rate(sum(r.grounded for r in judged), len(judged)),
        "grounded_interval": list(evalstats.wilson(sum(r.grounded for r in judged), len(judged)))
        if judged
        else None,
    }
    return out


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _interval(iv: Sequence[float] | None) -> str:
    return "" if not iv else f" [{100 * iv[0]:.0f}, {100 * iv[1]:.0f}]"


def markdown_section(summary: Mapping[str, Any] | None) -> list[str]:
    """The grounding block of a report (one model). Empty when no turn looked anything up."""
    if not summary:
        return []
    s = summary
    lines = [
        "",
        "### Handbook grounding",
        "",
        "Deterministic rules over what the loop stored (no model judge; `docs/retrieval-benchmark.md`, "
        '"Answer level"). Ignored is an upper bound: a paraphrase that quotes no formula and names '
        "nothing is not seen as use.",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Turns that looked something up or carry a spec | {s['turns']} ({s['searched']} searched) |",
    ]
    if s["judged_turns"]:
        lines += [
            f"| Relevant entry in the search results | {s['hit']}/{s['judged_turns']} "
            f"({_pct(s['hit_rate'])}{_interval(s['hit_interval'])} Wilson 95%) |",
            f"| Reciprocal rank of the first relevant entry (mean) | {s['mrr']:.3f} |",
            f"| Share of relevant entries retrieved (mean) | {_pct(s['mean_recall'])} |",
            f"| Reply used a relevant entry, of the turns that had one in context | "
            f"{s['used_relevant']}/{s['relevant_in_context_turns']} ({_pct(s['used_rate_given_context'])}) |",
            f"| ... by a strong rule (formula or later call) | {s['used_relevant_strong']} |",
            f"| Retrieved but ignored | {s['ignored']} |",
            f"| Retrieved, used and faithful | {s['grounded']}/{s['judged_turns']} "
            f"({_pct(s['grounded_rate'])}{_interval(s['grounded_interval'])} Wilson 95%) |",
        ]
    lines += [
        f"| Turns that quoted or named an entry that was not retrieved | {s['unretrieved_quoted_turns']} |",
        f"| Formulas in the replies | {s['formulas']}: {s['sourced']} sourced, {s['unchecked']} unchecked, "
        f"{s['contradicted']} contradicted |",
        f"| Attributed to the handbook, and not its statement | {s['misattributed']} of {s['attributed']} |",
        f"| Faithful turns (nothing contradicted or misattributed) | {s['faithful_turns']}/{s['turns']} |",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------------- comparison
def _by_case(results: Iterable[Mapping[str, Any]]) -> dict[str, list[GroundingRecord]]:
    out: dict[str, list[GroundingRecord]] = defaultdict(list)
    for r in results:
        rec = as_record(r.get("grounding"))
        if rec is not None and rec.judged:
            out[str(r["case_id"])].append(rec)
    return dict(out)


def _values(recs: Mapping[str, list[GroundingRecord]], metric: str) -> dict[str, list[float]]:
    return {c: [float(getattr(r, metric)) for r in rs] for c, rs in recs.items()}


def paired(
    old: Iterable[Mapping[str, Any]], new: Iterable[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """The paired comparison as data: per-case means over repeats on the shared cases (`evalstats`).

    Each metric's difference is paired by case id with a seeded case-level bootstrap interval, worded better,
    worse or no detectable difference; `grounded` also gets the exact McNemar test on the per-case outcome (the
    majority of the repeats). None when no judged case is in both runs.
    """
    a, b = _by_case(old), _by_case(new)
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    rows: list[dict[str, Any]] = []
    for metric, label in METRICS:
        diff = evalstats.paired_bootstrap(_values(a, metric), _values(b, metric))
        if diff is None:
            continue
        rows.append(
            {
                "metric": metric,
                "label": label,
                "baseline": diff.base_rate,
                "new": diff.new_rate,
                "difference": diff.difference,
                "ci": list(diff.ci),
                "verdict": diff.verdict,
            }
        )

    def majority(recs: Mapping[str, list[GroundingRecord]]) -> dict[str, bool]:
        return {c: sum(r.grounded for r in rs) * 2 >= len(rs) for c, rs in recs.items()}

    m = evalstats.mcnemar(majority(a), majority(b))
    return {
        "cases": len(shared),
        "repeats": max(len(v) for v in [*a.values(), *b.values()]),
        "metrics": rows,
        "mcnemar": {"gained": m.gained, "lost": m.lost, "p_value": m.p_value, "verdict": m.verdict},
    }


def compare_lines(old: Iterable[Mapping[str, Any]], new: Iterable[Mapping[str, Any]]) -> list[str]:
    """`paired`, as the lines of a comparison report."""
    data = paired(old, new)
    if data is None:
        return []
    lines = [
        "",
        "### Handbook grounding, paired by case",
        "",
        f"{data['cases']} shared case(s); per-case means over repeats, 95% case-level bootstrap interval of "
        "the difference (new minus baseline).",
        "",
        "| Measure | Baseline | New | Change | Verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in data["metrics"]:
        lines.append(
            f"| {r['label']} | {_pct(r['baseline'])} | {_pct(r['new'])} | "
            f"{100 * r['difference']:+.1f} points [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] "
            f"| {r['verdict']} |"
        )
    m = data["mcnemar"]
    lines += [
        "",
        'Exact McNemar on the per-case outcome "retrieved, used and faithful"'
        + (" (majority of repeats)" if data["repeats"] > 1 else "")
        + f": {m['gained']} gained, {m['lost']} lost, p = {m['p_value']:.3f} ({m['verdict']}).",
    ]
    return lines
