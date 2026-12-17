"""Explicit, user-authored research scope. Never infer a new mathematical assumption."""

import re
from collections.abc import Sequence

_FIELD = re.compile(
    r"(Target|Frame|Region|Method|Stop after|Units|Assumptions):[ \t]+([^\n]{1,240})", re.I
)
_REVISION = re.compile(
    r"(?:Reset assumptions|Replace assumptions|New assumptions|Change of assumptions):[ \t]+(.+)",
    re.I,
)


def research_scope(messages: Sequence[tuple[int, str]]) -> tuple[int, str]:
    """Return the last premise boundary and the current labelled scope, from user lines only."""
    values: dict[str, str] = {}
    boundary = 0
    for index, text in messages:
        for line in text.splitlines():
            if revision := _REVISION.fullmatch(line.strip()):
                boundary = index
                values.pop("assumptions", None)
                if len(revision[1]) <= 240:
                    values["assumptions"] = revision[1]
            elif match := _FIELD.fullmatch(line.strip()):
                key, value = match[1].lower(), match[2]
                if key == "assumptions" and key in values and values[key] != value:
                    boundary = index
                values[key] = value
    if not values:
        return boundary, ""
    note = (
        "Research request (user wording, not verified). Preserve the requested scope. "
        "Report the target using the relevant card, conditions and units. Respect the stopping point. "
        "If a required input is missing, ask for it.\n"
        + "\n".join(f"{key}: {value}" for key, value in values.items())
    )
    return boundary, note
