"""Finite LDA regressions against closed simplex integrals of complete assignments."""

from collections import Counter
from fractions import Fraction
from math import factorial, prod
from typing import Any

import pytest
from minerva_engine import Engine, LdaInput
from minerva_engine.testing import budget_limits
from pydantic import ValidationError

CORPUS = [[0, 0, 2], [1, 0], []]
TOPICS = [[0, 1, 2], [2, 0], []]
ALPHA = [2, 1, 3]
BETA = [1, 2, 4]


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def _request(**updates: Any) -> LdaInput:
    return LdaInput.model_validate(
        {"words": CORPUS, "topics": TOPICS, "alpha": ALPHA, "beta": BETA} | updates
    )


def _integrate_powers(powers: list[int]) -> Fraction:
    """Integrate a monomial over the standard simplex using factorials."""
    return Fraction(prod(map(factorial, powers)), factorial(sum(powers) + len(powers) - 1))


def _joint(assignments: list[list[int]]) -> Fraction:
    """Integrate over every document and topic simplex for this full assignment."""
    document_powers = []
    for document in assignments:
        histogram = Counter(document)
        document_powers.append([histogram[k] + alpha - 1 for k, alpha in enumerate(ALPHA)])
    word_powers = []
    tokens = [
        (w, z)
        for ws, zs in zip(CORPUS, assignments, strict=True)
        for w, z in zip(ws, zs, strict=True)
    ]
    for topic in range(len(ALPHA)):
        histogram = Counter(word for word, assigned in tokens if assigned == topic)
        word_powers.append([histogram[w] + beta - 1 for w, beta in enumerate(BETA)])
    # The Dirichlet prior normalizers are the same for every assignment and cancel.
    return prod(map(_integrate_powers, document_powers + word_powers), start=Fraction(1))


def test_exact_dirichlet_parameters_and_means_condition_on_supplied_assignments(
    engine: Engine,
) -> None:
    result = engine.lda_collapsed(_request())
    assert result.status == "ok"
    assert result.document_topic_parameters == [["3", "2", "4"], ["3", "1", "4"], ["2", "1", "3"]]
    assert result.document_topic_means == [
        ["1/3", "2/9", "4/9"],
        ["3/8", "1/8", "1/2"],
        ["1/3", "1/6", "1/2"],
    ]
    assert result.topic_word_parameters == [["3", "2", "4"], ["2", "2", "4"], ["1", "3", "5"]]
    assert result.topic_word_means == [
        ["1/3", "2/9", "4/9"],
        ["1/4", "1/4", "1/2"],
        ["1/9", "1/3", "5/9"],
    ]
    assert not result.held_out_topic_weights
    assert not result.held_out_topic_probabilities
    assert result.verification == ["Exact Dirichlet moment integrals"]
    assert "condition on all supplied assignments" in result.message


@pytest.mark.parametrize(("document", "position"), [(0, 0), (0, 1), (0, 2), (1, 0)])
def test_collapsed_conditional_matches_exhaustive_integrated_assignments(
    engine: Engine, document: int, position: int
) -> None:
    candidates = []
    joints = []
    for topic in range(len(ALPHA)):
        assignment = [row.copy() for row in TOPICS]
        assignment[document][position] = topic
        candidates.append(assignment)
        joints.append(_joint(assignment))
    total = sum(joints)
    expected = [joint / total for joint in joints]
    # The assigned topic of the target may change, but its leave-one-out conditional must not.
    for assignment in candidates:
        result = engine.lda_collapsed(
            _request(topics=assignment, document=document, token=position)
        )
        assert result.status == "ok", result
        assert list(map(Fraction, result.held_out_topic_probabilities)) == expected
        weights = list(map(Fraction, result.held_out_topic_weights))
        assert all(weight > 0 for weight in weights)
        assert [weight / sum(weights) for weight in weights] == expected
        assert len(result.verification) == 2


def test_exact_fractional_priors_and_unseen_topic_and_word(engine: Engine) -> None:
    result = engine.lda_collapsed(
        LdaInput(
            words=[[0]], topics=[[0]], alpha=["1/3", "0.5"], beta=["2/5", 1], document=0, token=0
        )
    )
    assert result.status == "ok"
    assert result.held_out_topic_weights == ["2/21", "1/7"]
    assert result.held_out_topic_probabilities == ["2/5", "3/5"]
    assert result.topic_word_means == [["7/12", "5/12"], ["2/7", "5/7"]]


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"topics": [[0], [2, 0], []]}, "shape_mismatch"),
        ({"document": 0}, "shape_mismatch"),
        ({"document": 2, "token": 0}, "index_invalid"),
        ({"document": 0, "token": -1}, "index_invalid"),
        ({"words": [[-1, 0, 2], [1, 0], []]}, "index_invalid"),
        ({"topics": [[0, 1, 3], [2, 0], []]}, "index_invalid"),
        ({"alpha": []}, "prior_invalid"),
        ({"alpha": [2, 0, 3]}, "prior_invalid"),
        ({"alpha": [2, "1/0", 3]}, "prior_invalid"),
        ({"alpha": [2, "alpha", 3]}, "prior_invalid"),
        ({"words": [[0] * 64, [0]], "topics": [[0] * 64, [0]]}, "resource_limit"),
    ],
)
def test_domain_refusal_withholds_every_result(
    engine: Engine, updates: dict[str, Any], reason: str
) -> None:
    result = engine.lda_collapsed(_request(**updates))
    assert result.status == ("resource_limit" if reason == "resource_limit" else "parse_error")
    assert result.reason == reason
    assert not result.document_topic_means
    assert not result.topic_word_means
    assert not result.held_out_topic_probabilities


@pytest.mark.parametrize(
    "updates", [{"words": [[True]]}, {"topics": [[1.0]]}, {"alpha": [1] * 13}, {"words": [[]] * 13}]
)
def test_schema_does_not_coerce_assignments_or_accept_unbounded_shapes(
    updates: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        _request(**updates)
