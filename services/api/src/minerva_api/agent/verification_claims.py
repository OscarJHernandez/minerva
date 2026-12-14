"""Replies that say a result was checked when no tool in the conversation checked anything, or call a claimed value
true that a tool of the turn compared and did not confirm.

A closed word list over the reply's own prose (formulas are not read). It only counts: the reply is never
rewritten or blocked, and the matched words are never kept (a count goes to `debug.unbacked_verification_claims`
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
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|without|nothing|neither|nor|none|unable|fail(?:s|ed)?\s+to|hasn't|haven't|"
    r"wasn't|weren't|isn't|aren't|didn't|doesn't|don't|can't|couldn't|won't|yet\s+to)\b|n't\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+|\n+")


def count_claims(text: str) -> int:
    """Sentences of `text` that claim a check was made (negated ones excluded)."""
    count = 0
    for sentence in _SENTENCE.split(text):
        match = _CLAIM.search(sentence)
        if match and not _NEGATION.search(sentence[: match.start()]):
            count += 1
    return count


def has_verified_result(
    trace: Iterable[Any], prior_evidence: Sequence[Mapping[str, Any]] = ()
) -> bool:
    """True if a tool result of this turn was accepted as verified, or an earlier turn left one."""
    if prior_evidence:  # rows are built only from steps that carried verified formulas
        return True
    for step in trace:
        evidence = getattr(step, "evidence", None)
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
