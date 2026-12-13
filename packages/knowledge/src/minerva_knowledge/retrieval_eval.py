"""Metrics for the retrieval benchmark: graded relevance, abstention, slices, intervals.

Pure functions over ranked entry ids and graded judgements; nothing here knows about the handbook, the
retrievers or the files. Intervals and paired comparisons come from `evalstats` (one definition of "a real
change" for every report).

Conventions (docs/retrieval-benchmark.md):

* A judgement is a grade 0-3 (3 states what was asked, 2 directly useful, 1 same topic). A pair that is not
  judged is *unjudged*, which is not the same as irrelevant: metrics treat it as not relevant (the usual
  pooling assumption) and `unjudged_share` says how much of a result list that assumption covers.
* "Relevant" for recall, precision, MRR and success means grade >= `RELEVANT_GRADE` (2). nDCG uses every
  grade with gain 2^g - 1.
* A query with no relevant entry has no recall, MRR or nDCG (None); it is a *negative* query only when the
  data says so, and then the right answer is an empty result (abstention).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .evalstats import McNemar, PairedDiff, bootstrap_ci, mcnemar, paired_bootstrap, wilson

RELEVANT_GRADE = 2
DEFAULT_KS = (1, 3, 5, 10)


# -- per-query metrics ---------------------------------------------------------------------------
def gain(grade: int) -> float:
    return float(2**grade - 1)


def _relevant(grades: Mapping[str, int], min_grade: int) -> set[str]:
    return {e for e, g in grades.items() if g >= min_grade}


def dcg(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    return sum(gain(grades.get(e, 0)) / math.log2(i + 2) for i, e in enumerate(ranked[:k]))


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """Normalised DCG with graded gains; None when no entry has a positive grade."""
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)
    if not ideal:
        return None
    best = sum(gain(g) / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
    return dcg(ranked, grades, k) / best


def recall_at_k(
    ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = RELEVANT_GRADE
) -> float | None:
    """Share of the relevant entries in the first k results; None when there are none."""
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    return len(relevant & set(ranked[:k])) / len(relevant)


def precision_at_k(
    ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = RELEVANT_GRADE
) -> float | None:
    """Share of the first k *positions* that are relevant (an empty list gives 0); None if none relevant."""
    relevant = _relevant(grades, min_grade)
    if not relevant or k < 1:
        return None
    return sum(1 for e in ranked[:k] if e in relevant) / k


def reciprocal_rank(
    ranked: Sequence[str],
    grades: Mapping[str, int],
    min_grade: int = RELEVANT_GRADE,
    k: int | None = None,
) -> float | None:
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    for i, e in enumerate(ranked[:k] if k else ranked):
        if e in relevant:
            return 1.0 / (i + 1)
    return 0.0


def success_at_k(
    ranked: Sequence[str], grades: Mapping[str, int], k: int, min_grade: int = RELEVANT_GRADE
) -> float | None:
    """1.0 when any relevant entry is in the first k, else 0.0; None when none is relevant."""
    relevant = _relevant(grades, min_grade)
    if not relevant:
        return None
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def unjudged_share(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """Share of the first k results with no judgement at all (None for an empty list)."""
    top = ranked[:k]
    if not top:
        return None
    return sum(1 for e in top if e not in grades) / len(top)


# -- one run over a query set --------------------------------------------------------------------
@dataclass(frozen=True)
class QueryRecord:
    """What the harness knows about one query and the answer it got."""

    id: str
    ranked: tuple[str, ...]  # entry ids in rank order; empty means the retriever abstained
    grades: Mapping[str, int]  # judgements for this query; empty for a negative query
    negative: bool
    slices: Mapping[str, str] = field(
        default_factory=dict
    )  # slice name -> value (kind, chapter, ...)


def per_query_metrics(rec: QueryRecord, ks: Sequence[int] = DEFAULT_KS) -> dict[str, float | None]:
    """Every per-query metric of a *positive* query (negatives have only abstention)."""
    out: dict[str, float | None] = {"mrr": reciprocal_rank(rec.ranked, rec.grades)}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(rec.ranked, rec.grades, k)
        out[f"ndcg@{k}"] = ndcg_at_k(rec.ranked, rec.grades, k)
    out["success@1"] = success_at_k(rec.ranked, rec.grades, 1)
    out["precision@3"] = precision_at_k(rec.ranked, rec.grades, 3)
    out["unjudged@10"] = unjudged_share(rec.ranked, rec.grades, 10)
    return out


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float
    n: int

    def to_json(self) -> dict[str, float | int]:
        return {
            "value": round(self.value, 4),
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "n": self.n,
        }


def mean_interval(values: Sequence[float], *, seed: int | None = None) -> Interval | None:
    if not values:
        return None
    kw = {} if seed is None else {"seed": seed}
    lo, hi = bootstrap_ci(values, **kw)
    return Interval(sum(values) / len(values), lo, hi, len(values))


def proportion_interval(successes: int, n: int) -> Interval | None:
    if n == 0:
        return None
    lo, hi = wilson(successes, n)
    return Interval(successes / n, lo, hi, n)


def metric_intervals(
    records: Sequence[QueryRecord], ks: Sequence[int] = DEFAULT_KS, *, intervals: bool = True
) -> dict[str, Interval]:
    """Mean of each metric over the positive queries that have a defined value, with a bootstrap interval."""
    columns: dict[str, list[float]] = {}
    for rec in records:
        if rec.negative:
            continue
        for name, value in per_query_metrics(rec, ks).items():
            if value is not None:
                columns.setdefault(name, []).append(value)
    if not intervals:  # slices with few queries: the mean only (low = high = value), no resampling
        return {
            n: Interval(sum(v) / len(v), sum(v) / len(v), sum(v) / len(v), len(v))
            for n, v in columns.items()
        }
    return {n: iv for n, v in columns.items() if (iv := mean_interval(v)) is not None}


@dataclass(frozen=True)
class Abstention:
    """Abstention = returning nothing. Precision: of the queries answered with nothing, how many were
    negative. Recall: of the negative queries, how many were answered with nothing. False abstention rate:
    positive queries answered with nothing."""

    negatives: int
    positives: int
    abstained_on_negative: int
    abstained_on_positive: int
    precision: Interval | None
    recall: Interval | None
    false_abstention: Interval | None

    def to_json(self) -> dict[str, object]:
        return {
            "negative_queries": self.negatives,
            "positive_queries": self.positives,
            "abstained_on_negative": self.abstained_on_negative,
            "abstained_on_positive": self.abstained_on_positive,
            "precision": self.precision.to_json() if self.precision else None,
            "recall": self.recall.to_json() if self.recall else None,
            "false_abstention_rate": self.false_abstention.to_json()
            if self.false_abstention
            else None,
        }


def abstention(records: Sequence[QueryRecord]) -> Abstention:
    neg = [r for r in records if r.negative]
    pos = [r for r in records if not r.negative]
    tp = sum(1 for r in neg if not r.ranked)
    fp = sum(1 for r in pos if not r.ranked)
    return Abstention(
        negatives=len(neg),
        positives=len(pos),
        abstained_on_negative=tp,
        abstained_on_positive=fp,
        precision=proportion_interval(tp, tp + fp),
        recall=proportion_interval(tp, len(neg)),
        false_abstention=proportion_interval(fp, len(pos)),
    )


HEADLINE = ("recall@1", "recall@5", "recall@10", "mrr", "ndcg@10", "success@1")


def slice_table(
    records: Sequence[QueryRecord], slice_name: str, ks: Sequence[int] = DEFAULT_KS
) -> dict[str, dict[str, object]]:
    """Headline metrics and abstention per value of one slice (kind, chapter, split, source ...)."""
    values = sorted({r.slices.get(slice_name, "") for r in records})
    table: dict[str, dict[str, object]] = {}
    for value in values:
        group = [r for r in records if r.slices.get(slice_name, "") == value]
        intervals = metric_intervals(group, ks, intervals=False)
        absent = abstention(group)
        row: dict[str, object] = {
            "queries": len(group),
            "positives": absent.positives,
            "negatives": absent.negatives,
        }
        for name in HEADLINE:
            if name in intervals:
                row[name] = intervals[name].to_json()
        if absent.negatives:
            row["abstention_recall"] = absent.recall.to_json() if absent.recall else None
        table[value] = row
    return table


# -- comparing two runs --------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricComparison:
    metric: str
    paired: PairedDiff | None


def compare_runs(
    base: Sequence[QueryRecord],
    new: Sequence[QueryRecord],
    metrics: Sequence[str] = ("success@1", "mrr", "ndcg@10", "recall@10"),
) -> dict[str, object]:
    """Paired comparison on the queries both runs answered: a paired bootstrap of the per-query difference
    for each metric (positive queries only) and an exact McNemar test on abstention decisions."""
    base_by = {r.id: r for r in base}
    new_by = {r.id: r for r in new}
    shared = sorted(set(base_by) & set(new_by))
    out: dict[str, object] = {"shared_queries": len(shared)}
    per_metric: dict[str, object] = {}
    for name in metrics:
        a: dict[str, list[float]] = {}
        b: dict[str, list[float]] = {}
        for qid in shared:
            if base_by[qid].negative:
                continue
            va = per_query_metrics(base_by[qid]).get(name)
            vb = per_query_metrics(new_by[qid]).get(name)
            if va is not None and vb is not None:
                a[qid] = [va]
                b[qid] = [vb]
        diff = paired_bootstrap(a, b)
        per_metric[name] = (
            None
            if diff is None
            else {
                "queries": diff.cases,
                "base": round(diff.base_rate, 4),
                "new": round(diff.new_rate, 4),
                "difference": round(diff.difference, 4),
                "ci": [round(diff.ci[0], 4), round(diff.ci[1], 4)],
                "verdict": diff.verdict,
            }
        )
    out["metrics"] = per_metric
    # The abstention decision: correct = empty on a negative query, non-empty on a positive one.
    base_ok = {q: (not base_by[q].ranked) == base_by[q].negative for q in shared}
    new_ok = {q: (not new_by[q].ranked) == new_by[q].negative for q in shared}
    mc: McNemar = mcnemar(base_ok, new_ok)
    out["decision_accuracy"] = {
        "base": round(sum(base_ok.values()) / len(shared), 4) if shared else None,
        "new": round(sum(new_ok.values()) / len(shared), 4) if shared else None,
        "gained": mc.gained,
        "lost": mc.lost,
        "p_value": round(mc.p_value, 4),
        "verdict": mc.verdict,
    }
    return out


# -- latency -------------------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 1]); 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float | int]:
    return {
        "calls": len(samples_ms),
        "p50_ms": round(percentile(samples_ms, 0.50), 3),
        "p95_ms": round(percentile(samples_ms, 0.95), 3),
        "p99_ms": round(percentile(samples_ms, 0.99), 3),
    }


def time_calls(
    run: Callable[[str], object], texts: Sequence[str], clock: Callable[[], float]
) -> list[float]:
    """Milliseconds per call of `run(text)`; the clock is injected so tests need no real time."""
    samples: list[float] = []
    for text in texts:
        start = clock()
        run(text)
        samples.append((clock() - start) * 1000.0)
    return samples
