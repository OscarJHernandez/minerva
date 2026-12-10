"""Exact Dirichlet updates, collapsed resampling and next-word prediction for LDA."""

from __future__ import annotations

import re
from fractions import Fraction
from math import prod
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictInt

from ..models import Status
from ..notation.models import InputCode, InputDiagnostic

_MAX_DOCUMENTS = 12
_MAX_DIMENSION = 12
_MAX_TOKENS = 64
_PriorText = Annotated[str, Field(max_length=32)]
_PriorEntry = StrictInt | _PriorText
_TokenRow = Annotated[list[StrictInt], Field(max_length=_MAX_TOKENS)]
_PLAIN_RATIONAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)")
LdaReason = Literal[
    "shape_mismatch", "index_invalid", "prior_invalid", "resource_limit", "verification_failed"
]


class LdaInput(BaseModel):
    words: list[_TokenRow] = Field(
        max_length=_MAX_DOCUMENTS,
        description="Corpus of zero-based word IDs, one list per document.",
    )
    topics: list[_TokenRow] = Field(
        max_length=_MAX_DOCUMENTS,
        description="Matching zero-based topic IDs for the assigned tokens.",
    )
    alpha: list[_PriorEntry] = Field(
        max_length=_MAX_DIMENSION,
        description="Explicit positive rational prior per topic, in topic ID order.",
    )
    beta: list[_PriorEntry] = Field(
        max_length=_MAX_DIMENSION,
        description="Explicit positive rational prior per word, in word ID order.",
    )
    document: StrictInt | None = Field(
        default=None, description="Zero-based document index, only for resampling."
    )
    token: StrictInt | None = Field(
        default=None,
        description="Zero-based token position, only for resampling. Its assignment is removed.",
    )
    predict_document: StrictInt | None = Field(
        default=None,
        description="Zero-based document index for next-word probabilities over the vocabulary, using all supplied assignments.",
    )


class LdaResult(BaseModel):
    status: Status
    reason: LdaReason | None = None
    diagnostic: InputDiagnostic | None = None
    message: str = ""
    document_topic_parameters: list[list[str]] = Field(default_factory=list)
    document_topic_means: list[list[str]] = Field(default_factory=list)
    topic_word_parameters: list[list[str]] = Field(default_factory=list)
    topic_word_means: list[list[str]] = Field(default_factory=list)
    held_out_topic_weights: list[str] = Field(default_factory=list)
    held_out_topic_probabilities: list[str] = Field(default_factory=list)
    predicted_document: int | None = None
    next_word_probabilities: list[str] = Field(default_factory=list)
    verification: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


def _fractions(values: list[int | str]) -> list[Fraction]:
    entries = [str(value) for value in values]
    if any(len(entry) > 32 or _PLAIN_RATIONAL.fullmatch(entry) is None for entry in entries):
        raise ValueError("a prior entry was not a supported rational")
    concentrations = [Fraction(entry) for entry in entries]
    if any(value <= 0 for value in concentrations):
        raise ValueError("a prior entry was not positive")
    return concentrations


def _means(weights: list[Fraction]) -> list[Fraction]:
    total = sum(weights)
    return [weight / total for weight in weights]


def _updated(alpha: list[Fraction], counts: list[list[int]]) -> list[list[Fraction]]:
    return [[prior + count for prior, count in zip(alpha, row, strict=True)] for row in counts]


def _rising(value: Fraction, count: int) -> Fraction:
    return prod((value + offset for offset in range(count)), start=Fraction(1))


def _integral(prior: list[Fraction], counts: list[int]) -> Fraction:
    """Dirichlet integral of a categorical sequence, without a histogram multiplicity."""
    numerator = prod(
        (_rising(value, count) for value, count in zip(prior, counts, strict=True)),
        start=Fraction(1),
    )
    return numerator / _rising(sum(prior, Fraction(0)), sum(counts))


def _integration_means(prior: list[Fraction], counts: list[int]) -> list[Fraction]:
    integral = _integral(prior, counts)
    moment = []
    for index in range(len(counts)):
        augmented = counts.copy()
        augmented[index] += 1
        moment.append(_integral(prior, augmented) / integral)
    return moment


def _check_posteriors(
    prior: list[Fraction],
    counts: list[list[int]],
    parameters: list[list[Fraction]],
    means: list[list[Fraction]],
) -> bool:
    prior_mass = sum(prior)
    return all(
        sum(parameter_row) == prior_mass + sum(count_row)
        and mean_row == _integration_means(prior, count_row)
        for count_row, parameter_row, mean_row in zip(counts, parameters, means, strict=True)
    )


def _word_prediction(
    document_mean: list[Fraction], topic_means: list[list[Fraction]]
) -> list[Fraction]:
    return [
        sum((theta * phi for theta, phi in zip(document_mean, column, strict=True)), Fraction(0))
        for column in zip(*topic_means, strict=True)
    ]


def _check_word_prediction(
    alpha: list[Fraction],
    beta: list[Fraction],
    document_counts: list[int],
    topic_word: list[list[int]],
    prediction: list[Fraction],
) -> bool:
    # For each possible appended (topic, word), only the target document
    # integral and that topic's word integral change. Divide each augmented
    # factor by its base integral and sum their products over the appended
    # topic. All other factors of the collapsed joint cancel exactly.
    document_ratios = _integration_means(alpha, document_counts)
    expected = [Fraction(0) for _ in beta]
    for document_ratio, word_counts in zip(document_ratios, topic_word, strict=True):
        for word, word_ratio in enumerate(_integration_means(beta, word_counts)):
            expected[word] += document_ratio * word_ratio
    return prediction == expected and sum(expected) == 1


def _collapsed_joint(
    alpha: list[Fraction],
    beta: list[Fraction],
    document_topic: list[list[int]],
    topic_word: list[list[int]],
) -> Fraction:
    document_integrals = (_integral(alpha, row) for row in document_topic)
    topic_integrals = (_integral(beta, row) for row in topic_word)
    return prod(document_integrals, start=Fraction(1)) * prod(topic_integrals, start=Fraction(1))


def _conditional(
    alpha: list[Fraction],
    beta: list[Fraction],
    document_topic: list[list[int]],
    topic_word: list[list[int]],
    document: int,
    word: int,
    original_topic: int,
) -> tuple[list[Fraction], list[Fraction]] | None:
    document_topic[document][original_topic] -= 1
    topic_word[original_topic][word] -= 1
    beta_total = sum(beta)
    # The document predictive denominator is shared by all topic candidates.
    weights = [
        (alpha[topic] + document_topic[document][topic])
        * (beta[word] + word_counts[word])
        / (beta_total + sum(word_counts))
        for topic, word_counts in enumerate(topic_word)
    ]
    conditional = _means(weights)
    joint_weights = []
    for topic, word_counts in enumerate(topic_word):
        document_topic[document][topic] += 1
        word_counts[word] += 1
        joint_weights.append(_collapsed_joint(alpha, beta, document_topic, topic_word))
        document_topic[document][topic] -= 1
        word_counts[word] -= 1
    if conditional != _means(joint_weights):
        return None
    return weights, conditional


def lda_collapsed(request: LdaInput) -> LdaResult:
    words, topics = request.words, request.topics
    documents, topic_count, vocabulary = len(words), len(request.alpha), len(request.beta)
    if (
        not documents
        or len(topics) != documents
        or any(len(w) != len(z) for w, z in zip(words, topics, strict=True))
    ):
        return LdaResult(
            status="parse_error",
            reason="shape_mismatch",
            diagnostic=InputDiagnostic(
                code=InputCode.LDA_SHAPE_MISMATCH, field="topics", recoverable=True
            ),
            message="Each document needs one topic assignment per word.",
        )
    if not topic_count or not vocabulary:
        return LdaResult(
            status="parse_error",
            reason="prior_invalid",
            diagnostic=InputDiagnostic(code=InputCode.LDA_PRIOR_INVALID, recoverable=True),
            message="Supply a positive prior per topic and word.",
        )
    if (
        documents > _MAX_DOCUMENTS
        or max(topic_count, vocabulary) > _MAX_DIMENSION
        or sum(map(len, words)) > _MAX_TOKENS
    ):
        return LdaResult(
            status="resource_limit",
            reason="resource_limit",
            message="Exact checking supports up to 12 documents, topics and word types, and 64 tokens.",
        )
    try:
        alpha, beta = _fractions(request.alpha), _fractions(request.beta)
    except (ValueError, ZeroDivisionError):
        return LdaResult(
            status="parse_error",
            reason="prior_invalid",
            diagnostic=InputDiagnostic(code=InputCode.LDA_PRIOR_INVALID, recoverable=True),
            message="Priors must be finite positive rational numbers.",
        )
    document, token = request.document, request.token
    predict_document = request.predict_document
    if predict_document is not None and not 0 <= predict_document < documents:
        return LdaResult(
            status="parse_error",
            reason="index_invalid",
            diagnostic=InputDiagnostic(
                code=InputCode.LDA_INDEX_INVALID, field="predict_document", recoverable=True
            ),
            message="The prediction document must be within the zero-based document range.",
        )
    if (document is None) != (token is None):
        return LdaResult(
            status="parse_error",
            reason="shape_mismatch",
            diagnostic=InputDiagnostic(code=InputCode.LDA_SHAPE_MISMATCH, recoverable=True),
            message="Supply both held-out indices, or omit both.",
        )
    if (
        document is not None
        and token is not None
        and not (0 <= document < documents and 0 <= token < len(words[document]))
    ) or any(
        not 0 <= index < bound
        for rows, bound in ((words, vocabulary), (topics, topic_count))
        for row in rows
        for index in row
    ):
        return LdaResult(
            status="parse_error",
            reason="index_invalid",
            diagnostic=InputDiagnostic(code=InputCode.LDA_INDEX_INVALID, recoverable=True),
            message="Each word, assigned topic, and held-out position must be within its zero-based range.",
        )

    document_topic = [[0] * topic_count for _ in words]
    topic_word = [[0] * vocabulary for _ in alpha]
    for document_counts, word_row, topic_row in zip(document_topic, words, topics, strict=True):
        for word, topic in zip(word_row, topic_row, strict=True):
            document_counts[topic] += 1
            topic_word[topic][word] += 1

    document_parameters = _updated(alpha, document_topic)
    topic_parameters = _updated(beta, topic_word)
    document_means = [_means(row) for row in document_parameters]
    topic_means = [_means(row) for row in topic_parameters]
    if not (
        _check_posteriors(alpha, document_topic, document_parameters, document_means)
        and _check_posteriors(beta, topic_word, topic_parameters, topic_means)
    ):
        return LdaResult(
            status="not_verified",
            reason="verification_failed",
            message="Dirichlet moment check failed.",
        )

    weights: list[Fraction] = []
    conditional: list[Fraction] = []
    prediction: list[Fraction] = []
    verification = ["Exact Dirichlet moment integrals"]
    message = "Dirichlet posteriors and means condition on all supplied assignments."
    if predict_document is not None:
        prediction = _word_prediction(document_means[predict_document], topic_means)
        if not _check_word_prediction(
            alpha, beta, document_topic[predict_document], topic_word, prediction
        ):
            return LdaResult(
                status="not_verified",
                reason="verification_failed",
                message="The next-word probabilities failed the integrated assignment check.",
            )
        verification.append("Exact collapsed append-one-token integrals summed over its topic")
        message += (
            " The next-word prediction uses every supplied assignment and sums over the new token's topic. "
            "Its entries are in word ID order."
        )
    if document is not None and token is not None:
        checked = _conditional(
            alpha,
            beta,
            document_topic,
            topic_word,
            document,
            words[document][token],
            topics[document][token],
        )
        if checked is None:
            return LdaResult(
                status="not_verified",
                reason="verification_failed",
                message="Collapsed joint check failed.",
            )
        weights, conditional = checked
        verification.append("Exact collapsed joint integrals for every topic")
        message += (
            " The collapsed conditional integrates out document-topic and topic-word probabilities and "
            "conditions on the other assignments and the held-out word."
        )

    return LdaResult(
        status="ok",
        message=message,
        document_topic_parameters=[list(map(str, row)) for row in document_parameters],
        document_topic_means=[list(map(str, row)) for row in document_means],
        topic_word_parameters=[list(map(str, row)) for row in topic_parameters],
        topic_word_means=[list(map(str, row)) for row in topic_means],
        held_out_topic_weights=list(map(str, weights)),
        held_out_topic_probabilities=list(map(str, conditional)),
        predicted_document=predict_document,
        next_word_probabilities=list(map(str, prediction)),
        verification=verification,
    )
