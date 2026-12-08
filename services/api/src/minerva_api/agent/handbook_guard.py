"""A handbook lookup is not a way around the exploration disclosure guard (`scope.py`).

A handbook card is shown to the user as it is, so the reply guard never sees it: `loop.py` checks the card's
text and the model's text against the open problem's markers and, on a hit, swaps the result for a refusal.
"""

from __future__ import annotations

import uuid
from typing import Any

from minerva_engine.notation.models import InputCode

from .events import Card
from .tools import ToolOutput

HANDBOOK_TOOLS = frozenset({"search_handbook", "get_entry"})


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _strings(v)]
    return []


def handbook_text(output: ToolOutput) -> str:
    """Everything a handbook result would show: the card's strings (what the user sees) and the model text."""
    return "\n".join([*_strings(output.card.data), output.card.title, output.for_model])


def handbook_withheld(tool: str) -> ToolOutput:
    """The answer for a handbook lookup whose result would reveal part of an open classic problem's
    solution before the user asked for it: nothing of the entries is shown or given to the model."""
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="error",
        title="Available on request",
        data={
            "message": "This handbook result would reveal part of the open problem's solution. Ask for a "
            'hint, or for the solution ("show me the solution"), and it is available.',
            "code": InputCode.SOLUTION_NOT_REQUESTED.value,
        },
    )
    return ToolOutput(
        card,
        "not shown: the handbook result would reveal part of the open exploration problem's solution, "
        "which the user has not asked for. Do not search again for the method, the curve or the result; "
        "say that a hint or the solution is available on request.",
        [],
        "not_requested",
        reason_code=InputCode.SOLUTION_NOT_REQUESTED.value,
    )
