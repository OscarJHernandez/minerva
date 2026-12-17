"""Choose rank fusion weights on development data, then evaluate fixed weights on separate sets."""

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from bench_tool_discovery import DATA, intents, paired, probes, rate
from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.evaluation.discovery import Catalog
from minerva_api.agent.evaluation.fusion import SIGNALS, signals
from minerva_api.agent.toolsets import group_of

TRANSFER = "d1b60bea45db42dad510a46c7d51af9ddb4e2abdeb4d5bd920d48b5031dfe2d4"


def core_audit():
    raw = DATA.with_name("tool_core_transfer.tsv").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "747b44ed93e4025b58bf18fb29dbe0ae2b39608e75bc697e76621d28e6a89de4"
    ):
        raise ValueError("core audit changed")
    return {
        "core_audit": [
            (text, {name} if name != "-" else set())
            for name, text in (line.split("\t") for line in raw.decode().splitlines())
        ]
    }


def datasets():
    raw = DATA.with_name("tool_transfer.tsv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRANSFER:
        raise ValueError("transfer cases changed")
    transfer = [
        (text, {name} if name != "-" else set())
        for name, text in (line.split("\t") for line in raw.decode().splitlines())
    ]
    evaluation = {
        "transfer": transfer,
        "paraphrases": [(p, e) for _, e, p in intents()],
        "challenge": [(p, e) for _, e, p in probes()],
    }
    seen = {p for rows in evaluation.values() for p, _ in rows}
    if len(seen) != sum(map(len, evaluation.values())):
        raise ValueError("duplicate evaluation prompt")
    development = []
    for suite in ("registry", "core"):
        for c in load_suite(suite):
            if c.history or c.tools_optional or c.informational or c.prompt in seen:
                continue
            seen.add(c.prompt)
            development.append((c.prompt, c.acceptable_tools))
    return {"development": development, **evaluation}


def inputs(index, suites):
    return json.dumps([index.documents, [p for rows in suites.values() for p, _ in rows]]).encode()


def fit(development):
    """Select weights on development positives. Then choose a separate abstention rule."""
    positives = [(s, e) for s, e in development if e]
    negatives = [s for s, e in development if not e]
    if not positives or not negatives:
        raise ValueError("calibration needs positive and negative examples")
    grid = list(product((0.5, 1, 2), (0.25, 0.5, 1), (1,), (0.125, 0.25, 0.5), (0.25, 0.5, 1, 2)))

    def quality(weights):
        ranks = [
            next((i for i, n in enumerate(s.combine(weights).ranking, 1) if n in e), 0)
            for s, e in positives
        ]
        return sum(i == 1 for i in ranks), sum(0 < i <= 3 for i in ranks)

    weights = max(grid, key=quality)
    yes = [(s.combine(weights), e) for s, e in positives]
    no = [s.combine(weights) for s in negatives]

    def utility(gate):
        correct = sum(r.choose(*gate) in e for r, e in yes)
        declined = sum(r.choose(*gate) is None for r in no)
        return correct * len(no) + declined * len(yes), correct

    gate = max(
        product((0, 0.1, 0.2, 0.3, 0.4, 0.5), (0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)), key=utility
    )
    return {
        "signals": list(SIGNALS),
        "weights": weights,
        "gate": gate,
        "weight_candidates": len(grid),
        "gate_candidates": 42,
    }


def grouped_difference(positive, baseline, combined):
    """Resample entire registered groups to keep repeated intents together."""
    groups = defaultdict(list)
    for (_, targets), before, after in zip(positive, baseline, combined, strict=True):
        name = min(targets)
        groups[group_of(name) or "core"].append(int(after) - int(before))
    blocks = [(sum(v), len(v)) for v in groups.values()]
    # Exact randomisation, swapping both selectors together within a group.
    dist = Counter({0: 1})
    for delta, _ in blocks:
        new = Counter()
        for value, count in dist.items():
            new[value + delta] += count
            new[value - delta] += count
        dist = new
    observed = sum(d for d, _ in blocks)
    rng = random.Random(7)  # noqa: S311 - reproducible resampling
    samples = []
    for _ in range(5000):
        resampled = rng.choices(blocks, k=len(blocks))
        samples.append(sum(d for d, n in resampled) / sum(n for d, n in resampled))
    samples.sort()
    return {
        "groups": len(blocks),
        "delta": round(observed / len(positive), 4),
        "cluster_bootstrap95": [round(samples[125], 4), round(samples[4874], 4)],
        "group_swap_p": sum(n for d, n in dist.items() if abs(d) >= abs(observed))
        / sum(dist.values()),
    }


def evaluate(samples, config):
    weights = config["weights"]
    gate = config["gate"]
    methods = {key: [int(k == key) for k in SIGNALS] for key in SIGNALS if key != "keyword"}
    methods["equal"] = [1] * len(SIGNALS)
    methods["fusion"] = weights
    for i, key in enumerate(SIGNALS):
        methods["without_" + key] = [v if j != i else 0 for j, v in enumerate(weights)]
    positive = [(s, e) for s, e in samples if e]
    negative = [s for s, e in samples if not e]
    metrics = {}
    hits = {}
    for key, w in methods.items():
        recs = [s.combine(w) for s, e in positive]
        ranks = [
            next((i for i, n in enumerate(r.ranking, 1) if n in e), 0)
            for r, (_, e) in zip(recs, positive, strict=True)
        ]
        hits[key] = [i == 1 for i in ranks]
        metrics[key] = {
            "top1": rate(hits[key]),
            "top3": rate([0 < i <= 3 for i in ranks]),
            "mrr": round(statistics.mean(1 / i if i else 0 for i in ranks), 4),
        }
    for key in methods:
        if key != "fusion":
            metrics[key]["fusion_vs_this"] = paired(hits[key], hits["fusion"])
    if len({group_of(min(e)) for _, e in positive}) > 1:
        metrics["primary"] = grouped_difference(positive, hits["minilm"], hits["fusion"])
    metrics["misses"] = [
        [i, sorted(e), list(s.combine(weights).ranking[:3])]
        for i, (s, e) in enumerate(samples, 1)
        if e and not e.intersection(s.combine(weights).ranking[:1])
    ]
    metrics["top1_by_group"] = {}
    for i, (_, targets) in enumerate(positive):
        group = group_of(min(targets)) or "core"
        row = metrics["top1_by_group"].setdefault(group, {"n": 0, "minilm": 0, "fusion": 0})
        row["n"] += 1
        for key in ("minilm", "fusion"):
            row[key] += hits[key][i]
    selected = [(s.combine(weights).choose(*gate), e) for s, e in positive]
    metrics["guarded"] = {
        "correct_all_positive": rate([n in e for n, e in selected]),
        "correct_when_selected": rate([n in e for n, e in selected if n]),
        "selected": rate([bool(n) for n, _ in selected]),
        "negative_abstention": rate([s.combine(weights).choose(*gate) is None for s in negative]),
        "false_activations": [
            [i, n]
            for i, (s, e) in enumerate(samples, 1)
            if not e and (n := s.combine(weights).choose(*gate))
        ],
        "wrong_suggestions": [[sorted(e), n] for n, e in selected if n and n not in e],
    }
    return metrics


def collect(index, suites, encoded, votes, development_only):
    raw = inputs(index, suites)
    scores = encoded["scores"]
    needed = len(suites["development"]) if development_only else len(scores)
    if len(votes) < needed:
        raise ValueError("missing model votes")
    if encoded["sha256"] != hashlib.sha256(raw).hexdigest() or len(scores) != sum(
        map(len, suites.values())
    ):
        raise ValueError("encoder inputs changed")
    result = {}
    i = 0
    for key, rows in suites.items():
        if development_only and key != "development":
            continue
        result[key] = []
        for text, expected in rows:
            v = votes[i]
            if (
                v["prompt_sha256"] != hashlib.sha256(text.encode()).hexdigest()
                or v["status"] != "stop"
                or v["selected"] not in [*index.names, "none"]
            ):
                raise ValueError("incomplete or mismatched model vote")
            result[key].append((signals(index, text, scores[i], v["selected"]), expected))
            i += 1
    if not development_only and i != len(votes):
        raise ValueError("unexpected number of votes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-audit", action="store_true")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--votes", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/reliability/fusion-config.json",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    index = Catalog(include_core=True)
    suites = core_audit() if args.core_audit else datasets()
    if args.core_audit and args.fit:
        parser.error("core audit is evaluation only")
    if args.export:
        args.export.write_bytes(inputs(index, suites))
        return
    if not args.scores or not args.votes:
        parser.error("provide both --scores and --votes")
    encoded = json.loads(args.scores.read_text())
    votes = [json.loads(line) for line in args.votes.read_text().splitlines()]
    samples = collect(index, suites, encoded, votes, args.fit)
    if args.fit:
        config = fit(samples["development"])
        config["primary_comparison"] = "fusion vs minilm, first rank, combined evaluation positives"
        print(json.dumps(config, indent=2))
        return
    config = json.loads(args.config.read_text())
    if config["signals"] != list(SIGNALS):
        raise ValueError("configuration signals changed")
    result = {
        "config": config,
        "encoder": encoded["model"],
        "revision": encoded["revision"],
        "inputs_sha256": encoded["sha256"],
        "votes_sha256": hashlib.sha256(args.votes.read_bytes()).hexdigest(),
    }
    for key, rows in samples.items():
        result[key] = evaluate(rows, config)
    if not args.core_audit:
        result["evaluation"] = evaluate(
            [row for k, rows in samples.items() if k != "development" for row in rows], config
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
