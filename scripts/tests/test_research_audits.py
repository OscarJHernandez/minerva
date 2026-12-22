"""Public offline checks. Neither the model nor an answer key enters the retrieval index."""

import importlib.util
import json
from pathlib import Path

from minerva_knowledge import KnowledgeBase


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"{name}.py")
    assert spec and spec.loader
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_source_review_expires_when_statement_or_locator_changes():
    audit = module("reference_audit")
    reviews = json.loads(audit.REVIEWS.read_text())
    kb = KnowledgeBase.load()
    counts, problems = audit.audit(kb, reviews)
    assert not problems and counts["located"] == len(kb.entries)
    assert counts["independent_cross_check"] == len(reviews)
    entry = kb.get("em.coulomb")
    assert entry and entry.reference
    original = entry.statement_latex
    entry.statement_latex = "F=0"
    assert audit.audit(kb, reviews)[1] == ["em.coulomb: stale or incomplete review"]
    entry.statement_latex = original
    entry.reference.locator = "wrong section"
    assert audit.audit(kb, reviews)[1] == ["em.coulomb: stale or incomplete review"]


def test_selector_report_and_paired_counts():
    bench = module("bench_tool_discovery")
    stored = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/benchmarks/tool-discovery.json").read_text()
    )
    measured, _ = bench.measure(bench.probes())
    assert measured == stored["challenge"]
    assert bench.rate([]) is None
    assert bench.paired([False] * 6, [True] * 6) == {
        "wins": 6,
        "losses": 0,
        "exact_two_sided_p": 0.03125,
    }
    assert bench.paired([True, False], [False, True])["exact_two_sided_p"] == 1


def test_every_tool_has_a_checked_intent_and_every_specialist_a_paraphrase():
    from minerva_api.agent.evaluation.cases import load_suite
    from minerva_api.agent.tools import TOOLS
    from minerva_api.agent.toolsets import GROUPS

    bench = module("bench_tool_discovery")
    cases = load_suite("registry")
    assert len(cases) == len(TOOLS)
    assert {c.expected_tool for c in cases} == set(TOOLS)
    assert len({c.prompt for c in cases}) == len(cases)
    for c in cases:
        assert c.expect_card and c.expect_card.status == "ok"
        assert c.reference and c.args and c.args.holds(c.reference.arguments)
        assert c.acceptable_tools == {c.reference.tool}
    stored = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/benchmarks/tool-discovery.json").read_text()
    )
    prompts = set()
    for key, rows in (("registry", bench.registry_rows()), ("paraphrases", bench.intents())):
        assert {domain for domain, _, _ in rows} == set(GROUPS)
        assert sorted(next(iter(expected)) for _, expected, _ in rows) == bench.catalog().names
        for _, _, text in rows:
            assert text.strip() and text not in prompts
            prompts.add(text)
        report, _ = bench.measure(rows)
        assert report == stored[key]


def test_local_selector_snapshot_accounts_for_every_prompt():
    from minerva_api.agent.evaluation.cases import cases_digest, load_suite
    from minerva_api.agent.tools import TOOLS

    bench = module("bench_tool_discovery")
    stored = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/benchmarks/tool-choice.json").read_text()
    )
    cases = [c for c in load_suite("registry") if c.expected_tool not in bench.UNMEASURED]
    assert stored["registry_digest"] == cases_digest(cases)
    for suite, targets in (
        ("registry", [c.expected_tool for c in cases]),
        ("paraphrases", [next(iter(t)) for _, t, _ in bench.intents() if not t & bench.UNMEASURED]),
        ("challenge", [next(iter(t), "none") for _, t, _ in bench.probes()]),
    ):
        result = stored[suite]
        misses = result["misses_by_row"]
        for row, (expected, observed) in misses.items():
            assert 1 <= int(row) <= len(targets)
            assert expected == targets[int(row) - 1] and expected != observed
            assert observed in TOOLS or observed == "none"
        for negative, metric in ((False, "correct"), (True, "abstained")):
            outcomes = [
                str(i) not in misses for i, t in enumerate(targets, 1) if (t == "none") == negative
            ]
            assert bench.rate(outcomes) == result[metric]
