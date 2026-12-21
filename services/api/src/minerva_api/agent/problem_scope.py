"""Check explicit, self-contained requests against proposed tool inputs."""

import re
from typing import Any

from .decay_route import decay_clarification, read_decay_request
from .statmech_route import read_bounded_levels

# Keep unit spelling and numeric separators intact. Leave compound questions,
# natural-unit conventions and references to prior calculations to the researcher.
_CONVERSION = re.compile(
    r"(?i:(?:please )?convert) (?P<value>[+-]?[0-9.,]+(?:/[0-9]+)?) "
    r"(?P<from_unit>[A-Za-z°]+) (?i:to|into) (?P<to_unit>[A-Za-z°]+)[.?!]?"
)


def explicit_conversion(source: str) -> dict[str, str] | None:
    match = _CONVERSION.fullmatch(" ".join(source.split())) if len(source) <= 256 else None
    return match.groupdict() if match else None


def formulation_issue(source: str, tool: str, arguments: dict[str, Any]) -> str:
    if tool == "convert_units" and (units := explicit_conversion(source)):
        if any(arguments.get(k) != v for k, v in units.items()) or arguments.get(
            "natural_constants"
        ):
            return "Keep the original value, unit capitalization and conversion direction. Ask before introducing natural units."
        if arguments.get("temperature_kind"):
            return "Ask whether the temperature is an absolute reading or a difference."
    if tool == "evaluate_numeric" and arguments.get("action") == "two_body_decay":
        if clarification := decay_clarification(source):
            return clarification
        if (decay := read_decay_request(source)) and any(
            arguments.get(k) != v for k, v in decay.arguments().items()
        ):
            return "The masses, selected daughter, momentum or requested endpoints differ from the question. Check the frame and emission direction."
    if (
        tool == "statistical_mechanics"
        and (levels := read_bounded_levels(source))
        and any(arguments.get(k) != v for k, v in levels.arguments().items())
    ):
        return "Use the specified ensemble, inverse temperature, energies and degeneracies in their original order."
    return ""
