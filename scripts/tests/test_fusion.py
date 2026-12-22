"""Test rank combination, controls, experiment separation and accounting without a model."""

import hashlib
import json
from pathlib import Path

import pytest
from minerva_api.agent.evaluation.discovery import Catalog
from minerva_api.agent.evaluation.fusion import SIGNALS, Signals, signals
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.toolsets import CORE_TOOLS, GROUPS, group_of

ROOT = Path(__file__).resolve().parents[2]

# The encoder scores and votes behind the committed reports were taken with this wording. Repeating them needs MiniLM and
# a local Qwen3 4B, so a reworded sentence is listed here, in `docs/reliability/tool-fusion.md` too, until the next run.
# Every other difference between the catalog and the measured inputs still fails the digest below.
REWORDED_SINCE = {
    "energy and normalized state through second order or order=3 or 4 (a degenerate one is refused: use "
    "degenerate). action=degenerate (matrix or 2D oscillator): first-order splitting and the good states, or order=2 to 4. "
    "action=terms: one `order` laid out as its sum over intermediate states (`component` for a state coefficient). "
    "`claims` checks the USER's own coefficients without showing the right ones. ": "energy and normalized state "
    "through second order or order=3 (a degenerate one is refused: use "
    "degenerate). action=degenerate (matrix only): first-order splitting and the good states. ",
    " V in x and y is the 2D isotropic oscillator, level n x + n y;": "",
    r"\sum {n=1}^{\infty} is evaluated if it converges.": "infinite sums are refused.",
    " Curves with corners or pieces (|u|, min, max, cases), cusps and a vertical start are handled.": "",
    "action=evaluate gives the value of the integral along explicit paths the USER plugs in (smooth, "
    "piecewise, parametric, singular at an end; two quadratures must agree). Finite-difference checks and "
    "stationary paths are run": "Numerical steps (action values, finite-difference checks, stationary paths) "
    "need numbers that only the USER can choose and are run",
}


def measured_inputs(bench, rows):
    index = Catalog(include_core=True)
    for now, then in REWORDED_SINCE.items():
        assert sum(now in d for d in index.documents) == 1, "no longer needed: remove this entry"
        index.documents = [d.replace(now, then) for d in index.documents]
    kept = zip(index.names, index.documents, strict=True)
    index.documents = [d for name, d in kept if name not in bench.UNMEASURED]
    return bench.inputs(index, rows)


@pytest.fixture(scope="module")
def bench():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import bench_tool_discovery
        import bench_tool_fusion

        patch.setattr(
            bench_tool_fusion, "UNMEASURED", bench_tool_discovery.UNMEASURED, raising=False
        )
        yield bench_tool_fusion


def test_fusion_split_and_report(bench):
    suites = {
        k: [(p, e) for p, e in rows if not e & bench.UNMEASURED]
        for k, rows in bench.datasets().items()
    }
    audit = bench.core_audit()
    prompts = [p for rows in {**suites, **audit}.values() for p, _ in rows]
    assert len(set(prompts)) == len(prompts) == 425
    measured = {g for g in GROUPS if not set(GROUP_TOOLS[g]) <= bench.UNMEASURED}
    assert {group_of(next(iter(e))) for _, e in suites["transfer"] if e} == measured
    assert {next(iter(e)) for _, e in audit["core_audit"] if e} == {*CORE_TOOLS, "load_tools"}
    config = json.loads((ROOT / "docs/reliability/fusion-config.json").read_text())
    assert config["signals"] == list(SIGNALS)
    for name, rows in [("tool-fusion", suites), ("tool-fusion-core", audit)]:
        report = json.loads((ROOT / f"docs/benchmarks/{name}.json").read_text())
        assert report["config"] == config

        assert report["inputs_sha256"] == hashlib.sha256(measured_inputs(bench, rows)).hexdigest()
        if "development" in rows:
            rows["evaluation"] = [r for k, v in rows.items() if k != "development" for r in v]
        for k, examples in rows.items():
            r = report[k]
            pos = sum(bool(e) for _, e in examples)
            assert r["fusion"]["top1"]["n"] == pos
            assert r["fusion"]["top1"]["hits"] == pos - len(r["misses"])
            for i, targets, shortlist in r["misses"]:
                assert set(targets) == examples[i - 1][1] and shortlist[0] not in targets
            for key in [
                "bm25",
                "lsa",
                "minilm",
                "model",
                "equal",
                *("without_" + s for s in SIGNALS),
            ]:
                pair = r[key]["fusion_vs_this"]
                assert (
                    r["fusion"]["top1"]["hits"] - r[key]["top1"]["hits"]
                    == pair["wins"] - pair["losses"]
                )
            abstained = r["guarded"]["negative_abstention"]
            if abstained:
                assert abstained["n"] == len(examples) - pos
                assert abstained["hits"] + len(r["guarded"]["false_activations"]) == abstained["n"]


def test_single_votes_cannot_invent_names_or_activate_a_group():
    index = Catalog(include_core=True)
    scores = [0.0] * len(index.names)
    s = signals(index, "Which subgroups of S3 are normal?", scores, "unknown")
    assert s.scores["model"] == {}
    assert not s.combine([0, 0, 0, 1, 1]).ranking
    assert not signals(index, "", scores, "group_theory").combine([1] * 5).ranking
    for bad in (scores[:-1], [float("nan")] * len(scores), [1.1] * len(scores)):
        with pytest.raises(ValueError):
            signals(index, "a question", bad, None)
    with pytest.raises(ValueError):
        s.combine([1, 1, -1, 1, 1])


def test_agreement_margin_and_ablation():
    s = Signals(
        dict(zip(SIGNALS, [{"A": 1}, {"A": 1}, {"B": 1}, {}, {"B": 1}], strict=True)),
        {"A": 0.6, "B": 0.3},
    )
    tie = s.combine([1] * 5)
    assert tie.ranking == ("A", "B") and tie.choose(0, 0.01) is None
    winner = s.combine([1, 1, 1, 0, 0])
    assert winner.choose(0.5, 0.5) == "A"
    assert winner.choose(0.7, 0.5) is None
    assert winner.choose(0.5, 0.51) is None


def test_group_swap_randomisation_pairs_related_prompts(bench):
    prompts = [(None, {name}) for name in ("group_theory", "lie_algebra", "neural_network")]
    result = bench.grouped_difference(prompts, [False] * 3, [True] * 3)
    assert result == {"groups": 2, "delta": 1, "cluster_bootstrap95": [1, 1], "group_swap_p": 0.5}


def test_fitting_does_not_read_evaluation_votes(bench):
    index = Catalog(include_core=True)
    suites = {
        "development": [("one", {"simplify"}), ("two", set())],
        "transfer": [("three", {"series"})],
    }
    encoded = {
        "sha256": hashlib.sha256(bench.inputs(index, suites)).hexdigest(),
        "scores": [[0.0] * len(index.names)] * 3,
    }
    votes = [
        {
            "selected": name,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "status": "stop",
        }
        for text, name in (("one", "simplify"), ("two", "none"))
    ]
    training = bench.collect(index, suites, encoded, votes, True)
    assert list(training) == ["development"]
    assert bench.fit(training["development"])["weight_candidates"] == 108
    with pytest.raises(ValueError, match="missing model votes"):
        bench.collect(index, suites, encoded, votes, False)
    with pytest.raises(ValueError, match="mismatched model vote"):
        bench.collect(index, suites, encoded, list(reversed(votes)), True)
