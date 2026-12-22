"""Compare the production group selector, lexical ranking and local latent semantic retrieval."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from minerva_api.agent.evaluation.cases import load_cases, load_suite
from minerva_api.agent.evaluation.discovery import catalog, suggestion
from minerva_api.agent.toolsets import group_of, groups_in_text, tool_names

DATA = Path(__file__).resolve().parents[1] / "services/api/tests/tool_discovery.tsv"
PIN = "ea6c1837e257b0380c07640fb74c44f6ee75ca822be5544381235d15422c62fa"

# Tools registered after the local-model reports (tool-choice, tool-fusion, tool-fusion-core) were measured. Repeating
# those needs Qwen3 4B and MiniLM, so their tests leave these tools out until the next run; then empty this set.
UNMEASURED = frozenset(
    {
        "check_trajectory",
        "finite_probability",
        "perturbation_series",
        "solve_conditions",
        "spin_multiplets",
    }
)


def probes():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != PIN:
        raise ValueError("tool discovery set has changed")
    return [
        (domain, {name} if name != "-" else set(), text)
        for domain, name, text in (line.split("\t") for line in DATA.read_text().splitlines())
    ]


def registry_rows():
    return [
        (g, {c.expected_tool}, c.prompt)
        for c in load_suite("registry")
        if (g := group_of(c.expected_tool))
    ]


def intents():
    data = DATA.with_name("tool_intents.tsv").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "83bc44c79000789cf466d941a802906af7a4074ef203929837f44e71ab0231f8"
    ):
        raise ValueError("tool intent set has changed")
    return [
        (group_of(name), {name}, text)
        for name, text in (line.split("\t") for line in data.decode().splitlines())
    ]


def rate(xs):
    n = len(xs)
    if not n:
        return None
    p = sum(xs) / n
    z = 1.959963984540054
    d = 1 + z * z / n
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    mid = (p + z * z / (2 * n)) / d
    return {
        "hits": sum(xs),
        "n": n,
        "wilson95": [round(max(0, mid - h), 4), round(min(1, mid + h), 4)],
    }


def paired(before, after):
    wins = sum(b and not a for a, b in zip(before, after, strict=True))
    losses = sum(a and not b for a, b in zip(before, after, strict=True))
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {"wins": wins, "losses": losses, "exact_two_sided_p": p}


def measure(rows, scores=None):
    index = catalog()
    results = []
    for number, (domain, expected, text) in enumerate(rows):
        active = groups_in_text(text)
        ranked = {}
        row = {"domain": domain, "positive": bool(expected)}
        for key in ("bm25", "lsa"):
            start = time.perf_counter_ns()
            ranked[key] = index.rank(text, lexical=key == "bm25")
            row[key + "_us"] = (time.perf_counter_ns() - start) / 1000
            rank = next((i for i, (name, _) in enumerate(ranked[key], 1) if name in expected), 0)
            row[key + "_rank"] = rank
        if scores is not None:
            neural = sorted(
                zip(index.names, scores[number], strict=True), key=lambda p: (-p[1], p[0])
            )
            if not all(math.isfinite(v) and abs(v) <= 1.00001 for _, v in neural):
                raise ValueError("invalid cosine")
            row["neural_rank"] = next(
                (i for i, (name, _) in enumerate(neural, 1) if name in expected), 0
            )
            extra = suggestion(neural)
            expanded = [*active, extra] if extra and extra not in active else active
            row["neural_augmented"] = (
                bool(expected.intersection(tool_names(expanded))) if expected else not expanded
            )
            row["neural_augmented_size"] = len(tool_names(expanded))
        group = suggestion(ranked["lsa"])
        for method, groups in (
            ("auto", active),
            ("lsa_only", [group] if group else []),
            ("augmented", [*active, group] if group and group not in active else active),
        ):
            names = tool_names(groups)
            row[method] = bool(expected.intersection(names)) if expected else not groups
            row[method + "_size"] = len(names)
        results.append(row)
    pos = [r for r in results if r["positive"]]
    neg = [r for r in results if not r["positive"]]
    report = {}
    methods = ["auto", "lsa_only", "augmented"]
    if scores is not None:
        methods.append("neural_augmented")
    for method in methods:
        report[method] = {
            "available": rate([r[method] for r in pos]),
            "abstained": rate([r[method] for r in neg]),
            "mean_schemas": round(statistics.mean(r[method + "_size"] for r in results), 3),
            "domains": {
                d: rate([r[method] for r in pos if r["domain"] == d])
                for d in sorted({r["domain"] for r in pos})
            },
        }
    for key in ["bm25", "lsa", "neural"] if scores is not None else ["bm25", "lsa"]:
        ranks = [r[key + "_rank"] for r in pos]
        report[key] = {
            "top1": rate([i == 1 for i in ranks]),
            "domain_top1": {
                domain: rate([r[key + "_rank"] == 1 for r in pos if r["domain"] == domain])
                for domain in sorted({r["domain"] for r in pos})
            },
            "top3": rate([0 < i <= 3 for i in ranks]),
            "mrr": round(statistics.mean(1 / i if i else 0 for i in ranks), 4),
        }
    for key, subset in (("coverage", pos), ("abstention", neg)):
        report[key + "_paired"] = paired(
            [r["auto"] for r in subset], [r["augmented"] for r in subset]
        )
        if scores is not None:
            report[key + "_neural_paired"] = paired(
                [r["auto"] for r in subset], [r["neural_augmented"] for r in subset]
            )
    if scores is not None:
        report["neural_rank_paired"] = paired(
            [r["bm25_rank"] == 1 for r in pos], [r["neural_rank"] == 1 for r in pos]
        )
    report["rank_paired"] = paired(
        [r["bm25_rank"] == 1 for r in pos], [r["lsa_rank"] == 1 for r in pos]
    )
    if len(pos) == len(index.names) and len(
        {next(iter(expected)) for _, expected, _ in rows}
    ) == len(index.names):
        report["by_tool"] = {
            next(iter(expected)): {
                k: v for k, v in row.items() if k.endswith("_rank") or k in methods
            }
            for (_, expected, _), row in zip(rows, results, strict=True)
        }
    return report, {
        key: round(statistics.median(r[key + "_us"] for r in results), 1) for key in ("bm25", "lsa")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    core = [
        (c.category, c.acceptable_tools, c.prompt)
        for c in load_cases()
        if c.expects_tool
        and not c.tools_optional
        and not c.informational
        and group_of(c.expected_tool)
    ]
    report = {"probe_sha256": PIN}
    suites = [
        ("development", core),
        ("challenge", probes()),
        ("registry", registry_rows()),
        ("paraphrases", intents()),
    ]
    inputs = json.dumps(
        [catalog().documents, [text for _, rows in suites for _, _, text in rows]]
    ).encode()
    report["inputs_sha256"] = hashlib.sha256(inputs).hexdigest()
    if args.export:
        args.export.write_bytes(inputs)
        raise SystemExit(0)
    scores = None
    if args.scores:
        encoded = json.loads(args.scores.read_text())
        if encoded["sha256"] != report["inputs_sha256"] or len(encoded["scores"]) != sum(
            len(rows) for _, rows in suites
        ):
            raise ValueError("scores do not match benchmark inputs")
        scores = encoded.pop("scores")
        report["encoder"] = encoded
    for key, rows in suites:
        data, latency = measure(rows, scores[: len(rows)] if scores is not None else None)
        if scores is not None:
            scores = scores[len(rows) :]
        report[key] = data
        print(key, "median microseconds", latency)
    path = DATA.parents[2].parent / "docs/benchmarks/tool-discovery.json"
    if args.scores:
        path = path.with_name("tool-discovery-neural.json")
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.check:
        if path.read_text() != content:
            raise SystemExit("tool discovery report is stale")
    elif args.write:
        path.write_text(content)
    else:
        print(content)
