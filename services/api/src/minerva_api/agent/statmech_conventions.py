"""Two statistical-mechanics conventions the USER may state in words (never the model, never guessed).

The phase-space cell of a classical system and whether copies are indistinguishable are the user's choice.
Besides the card's buttons they can be read from the user's own messages, by closed phrase lists only: a
phrase that ties the convention to a value the engine accepts. A negation in the sentence, two different
values, or any other form is not read, and the engine asks as before. The numbers of a numerical
evaluation and a sweep are never read from words. The model's text is never an input here.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_SENTENCE = re.compile(r"(?<!\d)[.;?\n]+|[.;?\n]+(?!\d)")
_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|without|isn't|aren't|don't|doesn't|cannot|can't)\b|n't"
)

_COPIES = r"(?:particles?|copies|copy|atoms?|molecules?|systems?|oscillators?|spins?)"
_INDISTINGUISHABLE = (
    re.compile(rf"\bindistinguishable\s+{_COPIES}\b"),
    re.compile(
        rf"\b{_COPIES}\s+(?:are|is)\s+(?:treated\s+as\s+|taken\s+to\s+be\s+)?indistinguishable\b"
    ),
    re.compile(r"\bidentical\s+(?:particles|copies|atoms|molecules)\b"),
    re.compile(r"\bgibbs\s+(?:factor|correction|counting)\b"),
    re.compile(r"\bdivid\w*\s+(?:the\s+)?(?:partition\s+function\s+)?by\s+n!"),
)
_DISTINGUISHABLE = (
    re.compile(rf"\bdistinguishable\s+{_COPIES}\b"),
    re.compile(
        rf"\b{_COPIES}\s+(?:are|is)\s+(?:treated\s+as\s+|taken\s+to\s+be\s+)?distinguishable\b"
    ),
)

# A cell value: h, hbar, 2 pi hbar (optionally bracketed), each with an optional whole exponent 1..9.
_VALUE = r"(?P<v>\(?2\*?pi\*?hbar\)?(?:\^\d)?|hbar(?:\^\d)?|h(?:\^\d)?)(?![\w^{])"
_CELL = (
    re.compile(
        r"phase[- ]?space\s+(?:cell|volume|measure|element|normali[sz]ation)"
        rf"(?:\s+(?:size|of|is|equals?|=|:))*\s*(?:size\s+)?(?:of\s+)?{_VALUE}"
    ),
    re.compile(rf"\bcell\s+(?:size\s+)?(?:of|is|=|equals?)\s+{_VALUE}"),
    re.compile(
        rf"\bdivid\w*\s+(?:the\s+)?(?:phase[- ]?space\s+)?(?:integral|measure|volume)?\s*by\s+{_VALUE}"
    ),
    re.compile(rf"\bin\s+units\s+of\s+{_VALUE}"),
)


def _normalise(sentence: str) -> str:
    s = sentence.lower()
    for a, b in (
        ("ħ", "hbar"),
        ("π", "pi"),
        ("\\hbar", "hbar"),
        ("\\pi", "pi"),
        ("\\cdot", "*"),
        ("\\left", ""),
        ("\\right", ""),
        ("\\,", ""),
        ("**", "^"),
        ("$", ""),
    ):
        s = s.replace(a, b)
    s = re.sub(r"\^\{(\d)\}", r"^\1", s)
    s = re.sub(r"\^\{[^}]*\}", "^?", s)  # an exponent that is not one digit is never read
    s = s.replace("{", "").replace("}", "")
    return s


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _engine_cell(value: str) -> str:
    """The cell as the text the engine's parser reads: `2*pi*hbar` and its powers, `h**3`."""
    v = value.replace("^", "**")
    v = (
        v.replace("2pi*hbar", "2*pi*hbar")
        .replace("2*pihbar", "2*pi*hbar")
        .replace("2pihbar", "2*pi*hbar")
    )
    return v


def _quote(sentence: str) -> str:
    return " ".join(sentence.split())[:120]


def read_conventions(user_messages: Sequence[str] | None) -> dict[str, Any]:
    """`{"phase_space_cell": "h**3", "identical": True, "sources": {name: short quote}}`; only what is read.

    A convention stated two different ways (in any of the messages) is dropped altogether.
    """
    cells: dict[str, str] = {}
    identical: dict[bool, str] = {}
    for message in user_messages or []:
        for raw in _SENTENCE.split(message):
            if not raw.strip():
                continue
            norm = _normalise(raw)
            negated = _NEGATION.search(norm) is not None
            for pattern in _CELL:
                for m in pattern.finditer(_compact_for_cell(norm)):
                    if negated:
                        cells["?"] = _quote(
                            raw
                        )  # a negated statement is ambiguous: it blocks reading
                    else:
                        cells.setdefault(_engine_cell(_compact(m.group("v"))), _quote(raw))
            ind = any(p.search(norm) for p in _INDISTINGUISHABLE)
            dis = any(p.search(norm) for p in _DISTINGUISHABLE)
            if negated and (ind or dis):
                identical.setdefault(True, _quote(raw))
                identical.setdefault(False, _quote(raw))  # ambiguous: forces "not read"
            elif ind and not dis:
                identical.setdefault(True, _quote(raw))
            elif dis and not ind:
                identical.setdefault(False, _quote(raw))
            elif ind and dis:
                identical.setdefault(True, _quote(raw))
                identical.setdefault(False, _quote(raw))
    out: dict[str, Any] = {}
    sources: dict[str, str] = {}
    if len(cells) == 1 and "?" not in cells:
        ((value, quote),) = cells.items()
        out["phase_space_cell"] = value
        sources["phase_space_cell"] = quote
    if len(identical) == 1:
        ((value_b, quote),) = identical.items()
        out["identical"] = value_b
        sources["identical"] = quote
    if sources:
        out["sources"] = sources
    return out


def _compact_for_cell(norm: str) -> str:
    """Spaces inside a value (`2 pi hbar`, `h ^ 3`) removed so the value patterns see it whole."""
    s = re.sub(r"\s*\^\s*", "^", norm)
    s = re.sub(r"2\s*\*?\s*pi\s*\*?\s*hbar", "2*pi*hbar", s)
    return s
