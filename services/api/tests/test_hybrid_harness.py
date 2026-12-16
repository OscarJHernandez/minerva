"""Hybrid tool discovery must never supply an argument, replace a group or dispatch a call."""

import json
from pathlib import Path

import pytest
from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.evaluation.cli import main
from minerva_api.agent.evaluation.discovery import Catalog
from minerva_api.agent.evaluation.hybrid import HybridPlan, digest
from minerva_api.agent.toolsets import GROUPS, group_of


def test_transfer_cases_have_real_targets_in_every_group():
    cases = load_suite("hybrid_probes")
    assert len(cases) == len(GROUPS) == len(set(c.prompt for c in cases))
    assert {group_of(c.expected_tool) for c in cases} == set(GROUPS)
    assert not {c.prompt for c in cases}.intersection(c.prompt for c in load_suite("registry"))
    for c in cases:
        assert c.expect_card and c.reference and c.args and c.args.holds(c.reference.arguments)


def test_hybrid_cache_is_keyed_by_exact_input_and_catalog(tmp_path: Path, capsys):
    c = next(c for c in load_suite("registry") if c.expected_tool == "evaluate_numeric")
    index = Catalog(include_core=True)
    scores = [float(name == c.expected_tool) for name in index.names]
    raw = {
        "catalog": digest(json.dumps(index.documents)),
        "rows": {digest(c.prompt): [c.expected_tool, scores]},
    }
    path = tmp_path / "cache.json"
    path.write_text(json.dumps(raw))
    plan = HybridPlan.load(path, [c.prompt])
    before = ["groups", "vector"]
    assert plan.augment(before, c.prompt) == ["groups", "vector", "numeric"]
    assert plan.augment(["numeric"], c.prompt) == ["numeric"]
    assert before == ["groups", "vector"]
    args = ["--suite", "registry", "--cases", c.id, "--tool-coverage"]
    assert main(args) == 0
    assert "0/1" in capsys.readouterr().out
    assert main([*args, "--hybrid-tools", str(path)]) == 0
    assert "1/1" in capsys.readouterr().out
    for extra in (["--semantic-tools"], ["--toolset", "all"]):
        with pytest.raises(SystemExit):
            main([*args, "--hybrid-tools", str(path), *extra])
    with pytest.raises(ValueError, match="missing"):
        HybridPlan.load(path, [c.prompt + " now"])
    for key, bad in (
        ("catalog", "stale"),
        ("rows", {digest(c.prompt): ["invented", scores]}),
        ("rows", {digest(c.prompt): [c.expected_tool, scores[:-1]]}),
    ):
        path.write_text(json.dumps(raw | {key: bad}))
        with pytest.raises(ValueError):
            HybridPlan.load(path, [c.prompt])
