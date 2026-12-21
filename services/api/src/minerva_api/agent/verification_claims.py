"""Replies that say a result was checked when no tool in the conversation checked anything, or call a claimed value
true that a tool of the turn compared and did not confirm.

A closed word list over the reply's own prose (formulas are not read). The loop appends an evidence note to flagged replies.
The matched words are never logged (a count goes to `debug.unbacked_verification_claims`
and to `AgentCompleted`). A sentence counts once. A negation earlier in the same sentence ("not verified",
"could not be cross-checked", "without checking") means the reply is saying the opposite, so it is not counted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_CLAIM = re.compile(
    r"""\b(?:
        verified
        | independent(?:ly)?\s+(?:second\s+)?(?:computation|computed|check(?:ed)?|verif\w+|calculat\w+|confirm\w+|derive[ds]?)
        | second\s+(?:independent\s+)?(?:computation|calculation|check|method)
        | cross-?\s?check(?:ed|s)?
        | double-?\s?check(?:ed|s)?
        | confirmed\s+(?:numerically|symbolically|independently)
        | (?:numerically|symbolically|independently)\s+(?:confirmed|verified|checked)
        | checked\s+(?:numerically|symbolically|independently)
        | (?:symbolic|numeric(?:al)?)\s+confirmation
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|without|nothing|neither|nor|none|unable|fail(?:s|ed)?\s+to|hasn't|haven't|"
    r"wasn't|weren't|isn't|aren't|didn't|doesn't|don't|can't|couldn't|won't|yet\s+to)\b|n't\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+|\n+")


# An infinitive suggests a possible next step. A later affirmative claim still counts.
_PROPOSED_CHECK = re.compile(
    r"\bto\s+(?:independently\s+(?:derive|check|verify|confirm)|cross[- ]?check|double[- ]?check)\b",
    re.IGNORECASE,
)


def count_claims(text: str) -> int:
    """Sentences of `text` that claim a check was made (negated ones excluded)."""
    count = 0
    for sentence in _SENTENCE.split(text):
        sentence = _PROPOSED_CHECK.sub(" ", sentence)
        match = _CLAIM.search(sentence)
        if match and not _NEGATION.search(sentence[: match.start()]):
            count += 1
    return count


def has_verified_result(
    trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> bool:
    """True if a tool result of this turn was accepted as verified, or an earlier turn left one."""
    for row in prior_evidence:
        record = row.get("evidence")
        if not isinstance(record, Mapping) or record.get("check") != "lookup":
            return True
    for step in trace:
        evidence = getattr(step, "evidence", None)
        if getattr(evidence, "check", None) == "lookup":
            continue
        if (
            getattr(step, "name", None) == "electromagnetism"
            and getattr(step, "arguments", {}).get("action") == "setup"
        ):
            continue
        if getattr(step, "status", None) == "ok" and evidence is not None and evidence.accepted:
            return True
    return False


def unbacked_claims(
    texts: Iterable[str], trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> int:
    """How many sentences of the reply claim a check although no verified result exists in the conversation."""
    if has_verified_result(trace, prior_evidence):
        return 0
    return sum(count_claims(t) for t in texts)


_RELATION = re.compile(r"=|<|>|\\(?:le|ge|leq|geq|neq|ne|approx|equiv|sim|propto)\b")
_NOT_ESTABLISHED = ("unchecked", "contradicted")


def _sentences(segments: Iterable[Any]) -> Iterable[tuple[str, list[Any]]]:
    """A text block's sentences as (words, formula segments): formulas are atoms, a sentence ends only in text."""
    words: list[str] = []
    formulas: list[Any] = []
    for segment in segments:
        if getattr(segment, "type", None) == "text":
            pieces = _SENTENCE.split(segment.value)
            words.append(pieces[0])
            for piece in pieces[1:]:
                yield "".join(words), formulas
                words, formulas = [piece], []
        else:
            formulas.append(segment)
    yield "".join(words), formulas


def unchecked_formula_claims(
    blocks: Iterable[Any], trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> int:
    """Sentences that claim a check was made and show a relation the claim check left unchecked (or contradicted),
    although verified results exist (without any, `unbacked_claims` already counts the sentence). QA 2026-12-16: the
    tool verified f, the reply said "simplifies, with symbolic confirmation, to" the negative of f. The formula is
    marked unchecked; the sentence around it still lends it the tool's authority. The loop flags this separately from the formula mark."""
    if not has_verified_result(trace, prior_evidence):
        return 0
    count = 0
    for block in blocks:
        if getattr(block, "kind", None) != "text":
            continue
        for words, formulas in _sentences(block.segments):
            match = _CLAIM.search(words)
            if not match or _NEGATION.search(words[: match.start()]):
                continue
            if any(
                getattr(f, "status", None) in _NOT_ESTABLISHED and _RELATION.search(f.value)
                for f in formulas
            ):
                count += 1
    return count


# What a reply says when it calls a claimed value true (QA after PR 310: "The claim holds." after `integrate` said the
# user's value could NOT be compared). Read only in a sentence that also names what is claimed, so "the series
# converges" or "this holds for x > 0" in passing is not counted.
_AFFIRM = re.compile(
    r"""\b(?:
        holds
        | is\s+(?:correct|right|true|valid|confirmed|verified|exact)
        | checks?\s+out
        | (?:is\s+|was\s+|been\s+)?(?:confirmed|verified)
        | agrees?
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_SUBJECT = re.compile(
    r"\b(?:claims?|claimed|values?|identity|identities|statement|equality|equation|answer|formula|result)\b",
    re.IGNORECASE,
)
_VERDICTS = ("confirmed", "differs", "not_confirmed")


def count_affirmations(text: str) -> int:
    """Sentences of `text` that call a claimed value true (negated ones excluded)."""
    count = 0
    for sentence in _SENTENCE.split(text):
        match = _AFFIRM.search(sentence)
        if match and _SUBJECT.search(sentence) and not _NEGATION.search(sentence[: match.start()]):
            count += 1
    return count


def uncompared_claims(texts: Iterable[str], trace: Iterable[Any]) -> int:
    """Sentences that call the user's claimed value true although a tool of this turn compared it and none confirmed
    it (`differs` or `not_confirmed`). Other verified results do not back it: only the comparison of that value can."""
    verdicts = [getattr(step, "claim_verdict", None) for step in trace]
    verdicts = [v for v in verdicts if v in _VERDICTS]
    if not verdicts or "confirmed" in verdicts:
        return 0
    return sum(count_affirmations(t) for t in texts)


# A gamma-matrix identity the user states (QA 2026-12-16: a correct four-dimensional identity of theirs was called
# "not right" after a `contract` in d dimensions, never checked with `equivalent`). The user's own message only.
_GAMMA_EQUATION = re.compile(r"\\gamma|\\slashed|\\not\s*p", re.IGNORECASE)
_WRONG = re.compile(
    r"""\b(?:
        (?:is|are|was)\s+(?:not|n't)\s+(?:right|correct|true|valid|an\s+identity)
        | (?:isn't|aren't|wasn't)\s+(?:right|correct|true|valid|an\s+identity)
        | not\s+(?:right|correct|valid)
        | incorrect | wrong | false | mistaken
        | (?:does|do|did)\s+not\s+hold | (?:doesn't|don't|didn't)\s+hold
        | no,\s+(?:that|this|it)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
GAMMA_VERDICT_TOOL_NOTE = (
    "note: this is a result in the dimension of this call; a d-dimensional `contract` or `trace` does not refute a "
    "statement the user made in four dimensions. Before telling the user their gamma identity is wrong, run "
    "`equivalent` on their exact statement in their dimension."
)


def states_gamma_equation(text: str) -> bool:
    """True if the user's message writes a gamma-matrix equation (a gamma and an `=`)."""
    return "=" in text and _GAMMA_EQUATION.search(text) is not None


def count_wrong_verdicts(text: str) -> int:
    """Sentences of `text` that tell the user they are wrong (a closed word list; a negation just before a bare
    "wrong", "incorrect" or "false" turns it round: "not wrong", "isn't incorrect")."""
    count = 0
    for sentence in _SENTENCE.split(text):
        match = _WRONG.search(sentence)
        if not match:
            continue
        word = match.group(0).lower()
        if word in ("incorrect", "wrong", "false", "mistaken") and _NEGATION.search(
            sentence[: match.start()]
        ):
            continue
        count += 1
    return count


def uncompared_gamma_verdicts(user_text: str, texts: Iterable[str], trace: Iterable[Any]) -> int:
    """Sentences that tell the user their gamma-matrix identity is wrong although no `dirac_algebra` call of this turn
    compared that statement (`equivalent`) or a bilinear identity (`bilinear`). The loop flags this separately from the formula mark."""
    if not states_gamma_equation(user_text):
        return 0
    for step in trace:
        arguments = getattr(step, "arguments", None) or {}
        if (
            getattr(step, "name", None) == "dirac_algebra"
            and arguments.get("action") in ("equivalent", "bilinear", "bilinear_decompose")
            and getattr(step, "status", None) in ("ok", "not_verified")
        ):
            return 0
    return sum(count_wrong_verdicts(t) for t in texts)
