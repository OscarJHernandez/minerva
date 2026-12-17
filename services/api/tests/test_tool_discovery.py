"""Selector safety properties and a frozen, cross-domain retrieval challenge."""

import hashlib
from pathlib import Path

import pytest
from minerva_api.agent.evaluation import discovery
from minerva_api.agent.tools import TOOLS
from minerva_api.agent.toolsets import group_of, groups_in_text, tool_names


def test_challenge_is_pinned_and_retrieval_cannot_remove_tools() -> None:
    data = Path(__file__).with_name("tool_discovery.tsv").read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "ea6c1837e257b0380c07640fb74c44f6ee75ca822be5544381235d15422c62fa"
    )
    prompts = set()
    for line in data.decode().splitlines():
        _, tool, text = line.split("\t")
        assert text not in prompts
        prompts.add(text)
        assert tool == "-" or (tool in TOOLS and group_of(tool))
        before = groups_in_text(text)
        original = before.copy()
        after = discovery.augment(before, text)
        assert before == original == after[: len(before)]
        assert len(set(after)) == len(after) <= len(before) + 1
        assert set(tool_names(before)).issubset(tool_names(after))


def test_ambiguous_neighbours_and_noise_abstain() -> None:
    assert discovery.suggestion([("group_theory", 0.86), ("neural_network", 0.85)]) is None
    assert discovery.suggestion([("group_theory", 0.86), ("lie_algebra", 0.85)]) == "groups"
    assert discovery.suggestion([("neural_network", 0.1)]) is None
    for noise in ("", "     ", "🧩", "a" * 4097):
        assert discovery.augment(["matrix"], noise) == ["matrix"]


def test_failure_preserves_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> None:
        raise RuntimeError("offline")

    monkeypatch.setattr(discovery, "catalog", unavailable)
    assert discovery.augment(["statistics"], "normal sample") == ["statistics"]


@pytest.mark.parametrize(
    "name",
    [
        "group_theory",
        "neural_network",
        "transformer",
        "linear_gaussian",
        "electromagnetism",
        "lie_algebra",
        "optimisation",
        "hypothesis_test",
    ],
)
def test_ranker_recovers_own_document_as_a_sanity_check(name: str) -> None:
    index = discovery.catalog()
    for lexical in [True, False]:
        assert index.rank(TOOLS[name].description[:4096], lexical=lexical)[0][0] == name


def test_network_and_mixture_terms_offer_groups_without_dispatching():
    for text in ("one hidden layer", "Leaky-ReLU weights", "a rectified layer", "GELU activation"):
        assert "ml_models" in groups_in_text(text)
    for text in ("mixture responsibilities", "normal components with unknown responsibilities"):
        assert "bayes_time" in groups_in_text(text)
    assert "bayes_time" not in groups_in_text("normal components of the electric field")
    assert "ml_models" not in groups_in_text("a layer of charge on a sphere")


def test_inverse_kernel_discovery_requires_operator_context():
    for text in (
        "Find the inverse kernel of the Dirichlet Laplacian",
        "Find the Dirichlet inverse kernel on this interval",
        "Inverse kernel of -d²/du² with zero values at either end",
    ):
        assert "green" in groups_in_text(text)
    assert "green" not in groups_in_text(
        "Find the inverse kernel of a Gaussian process covariance matrix"
    )
