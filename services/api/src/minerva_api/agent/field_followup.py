"""Recover a scoped subset of an earlier checked field card when the model times out."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from minerva_engine.field_report import FieldToolReport
from pydantic import ValidationError

from .events import Card

_REFERENCE = re.compile(
    r"\b(?:the|your|previous|earlier|prior|that) (?:checked |result )?card\b", re.I
)
_SHOW_CARD = re.compile(
    r"\b(?:show|repeat|restate) (?:me )?(?:the|your|that) (?:previous |earlier |checked )?card\b",
    re.I,
)


def is_card_restatement(text: str) -> bool:
    """A closed restatement command that asks for no additional deduction."""
    return _SHOW_CARD.fullmatch(text.strip().rstrip(".!?").rstrip()) is not None


def earlier_field_card(
    text: str, blocks: Sequence[Mapping[str, Any]], trace: Sequence[Mapping[str, Any]]
) -> Card | None:
    if not _REFERENCE.search(text):
        return None
    candidates = [
        card
        for block in blocks
        if block.get("kind") == "card"
        and isinstance(card := block.get("card"), dict)
        and card.get("type") == "field_tool"
        and any(
            step.get("id") == card.get("id")
            and step.get("name") == card.get("tool")
            and step.get("status") == "ok"
            and not step.get("repeated")
            for step in trace
        )
    ]
    if len(candidates) != 1:
        return None
    try:
        card = Card.model_validate(candidates[0])
        report = FieldToolReport.model_validate(card.data)
    except ValidationError:
        return None
    if report.status.value != "ok" or not report.checks:
        return None
    if any(not isinstance(check, str) and not check.passed for check in report.checks):
        return None
    if not _SHOW_CARD.search(text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        labels = [re.findall(r"[a-z0-9]+", row.label.lower()) for row in report.rows]
        common = set.intersection(*(set(label) for label in labels)) if labels else set()
        phrase = " " + " ".join(words) + " "
        keywords = set(words) - common
        # A verbatim row label is unambiguous. For natural wording require two
        # distinguishing words; shared family names (e.g. heat kernel) are not enough.
        selected = [
            row
            for row, label in zip(report.rows, labels, strict=True)
            if " " + " ".join(label) + " " in phrase or len(set(label) & keywords) >= 2
        ]
        if not selected:
            return None
        report = report.model_copy(update={"rows": selected})
    if not report.rows:
        return None
    return card.model_copy(update={"data": report.model_dump(mode="json")})
