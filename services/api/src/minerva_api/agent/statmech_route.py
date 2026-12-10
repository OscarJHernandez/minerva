"""Close a bounded explicit-spectrum request from its checked canonical partition card."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from minerva_engine import StatMechResult
from pydantic import ValidationError

from .events import Card

_NUM = r"[+-]?(?:\d{1,12}/\d{1,12}|\d{1,12}(?:\.\d{1,12})?)"
_INT = r"[1-9]\d{0,8}"


def _level(label: str) -> str:
    return (
        rf"(?:the )?{label}(?: energy is|(?: energy)? level has energy|(?: energy)? level at energy)"
        rf" (?P<{label}_energy>{_NUM}) with degeneracy (?P<{label}_deg>{_INT})"
    )


_PREMISES = re.compile(
    r"(?:(?:for|consider) )?a (?:(?:fictitious|hypothetical) )?two[- ]level system "
    r"(?:at|with) inverse temperature (?:beta|β)[,.] "
    rf"{_level('ground')},? and {_level('excited')}\. "
)
_REQUEST = re.compile(
    r"in the canonical ensemble,? "
    r"(?:can you |please )?(?:check|compute|find|give|verify) "
    r"(?:its|the) partition function and "
    r"(?:the probability of (?:being anywhere in|occupying) the (?P<level>ground|excited)(?: energy)? level"
    r"|the probabilities of both levels)"
    r"(?: (?:using|with) the statistical mechanics tool)?[.?!] "
    r"(?:please )?stop (?:at|after) (?:those|these|the) (?:two )?results[.!]?"
)
_TABLE = re.compile(
    r"(?:in the )?canonical ensemble at inverse temperature (?:beta|β)[.,:] "
    rf"energies\s*[:=]\s*\[\s*(?P<energies>{_NUM}(?:\s*,\s*{_NUM}){{1,7}})\s*\][;,]?\s*(?:and )?"
    rf"degeneracies\s*[:=]\s*\[\s*(?P<degeneracies>{_INT}(?:\s*,\s*{_INT}){{1,7}})\s*\]\. "
    r"(?:please )?(?:only report|report only|give only) the partition function and "
    r"(?:the probabilities of (?:all|both) levels|the probability of each level)[.!]?"
)


@dataclass(frozen=True)
class BoundedLevels:
    levels: tuple[tuple[str, str], ...]
    labels: tuple[str, ...]
    target: str | None

    def arguments(self) -> dict[str, object]:
        return {
            "action": "partition",
            "ensemble": "canonical",
            "temperature": "beta",
            "system": {
                "kind": "levels",
                "levels": [
                    {"energy": energy, "degeneracy": degeneracy}
                    for energy, degeneracy in self.levels
                ],
            },
        }


def read_bounded_levels(source: str) -> BoundedLevels | None:
    if len(source) > 1000:
        return None
    text = " ".join(source.casefold().split())
    if table := _TABLE.fullmatch(text):
        energies = tuple(item.strip() for item in table["energies"].split(","))
        degeneracies = tuple(item.strip() for item in table["degeneracies"].split(","))
        if len(energies) != len(degeneracies):
            return None
        try:
            if len({Fraction(energy) for energy in energies}) != len(energies):
                return None
        except (ValueError, ZeroDivisionError):
            return None
        return BoundedLevels(
            tuple(zip(energies, degeneracies, strict=True)),
            tuple(f"level {i}" for i in range(1, len(energies) + 1)),
            None,
        )
    premises = _PREMISES.match(text)
    if premises is None or (request := _REQUEST.fullmatch(text[premises.end() :])) is None:
        return None
    ground = premises["ground_energy"]
    excited = premises["excited_energy"]
    try:
        if Fraction(ground) >= Fraction(excited):
            return None
    except (ValueError, ZeroDivisionError):
        return None
    return BoundedLevels(
        ((ground, premises["ground_deg"]), (excited, premises["excited_deg"])),
        ("the ground level", "the excited level"),
        f"the {request['level']} level" if request["level"] else None,
    )


def bounded_statmech_close(card: Card, user_text: str) -> str:
    request = read_bounded_levels(user_text)
    if request is None or card.tool != "statistical_mechanics" or card.data.get("answers"):
        return ""
    from .tools import TOOLS

    expected = TOOLS["statistical_mechanics"].args_model.model_validate(request.arguments())
    if expected.model_dump(mode="json") != card.data.get("args"):
        return ""
    try:
        result = StatMechResult.model_validate(card.data.get("result"))
    except ValidationError:
        return ""
    if (
        result.status != "ok"
        or result.action != "partition"
        or result.ensemble != "canonical"
        or not result.verification.passed
        or [row.level for row in result.level_probabilities]
        != list(range(1, len(request.levels) + 1))
    ):
        return ""
    partition = next((q for q in result.quantities if q.name == "Z" and q.latex), None)
    if partition is None:
        return ""
    rows = []
    for label, row in zip(request.labels, result.level_probabilities, strict=True):
        if request.target is None or request.target == label:
            rows.append(
                f"- **Probability of {label}** is ${row.probability_latex}$ for energy "
                f"${row.energy_latex}$ and degeneracy ${row.degeneracy_latex}$."
            )
    return "\n".join(
        [
            f"- **Partition function** is ${partition.latex}$.",
            *rows,
            "",
            "An independent numerical evaluation agreed with the partition function and level probabilities.",
        ]
    )
